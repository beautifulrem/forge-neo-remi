"""A model the backend refuses to run (``UnsupportedModelError``: an SVDQuant
FP4 file before RTX 50, an INT4 Flux file on one) reaches the caller with its
message: ``/sdapi/v1`` answers 422 as ``POST /api/v2/models/reload`` does (it
answered a 500 with an error id, the reason only in the server log), and a
WebUI job records it as its error."""

from __future__ import annotations

import pytest

from remi.jobs.store import FAILED
from remi.server.testing import FakeState, StubExecutor, server_app

REASON = "svdq-fp4_r32-flux.1-dev.safetensors: an SVDQuant FP4 checkpoint cannot run on this GPU (NVIDIA L4): FP4 files need an RTX 50-series GPU; use the INT4 file (svdq-int4_...)"


def refusal():
    from backend.loader import UnsupportedModelError

    return UnsupportedModelError(REASON)


@pytest.fixture
def sdapi_client(webui, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from modules import shared

    from remi.jobs import run_inline
    from remi.server import Services, create_app
    from remi.server.auth import Auth

    monkeypatch.setattr(shared, "state", FakeState())
    services = Services.create(tmp_path / "data", dispatch=run_inline, realtime=False, housekeeping=False)
    try:
        app = create_app(services=services, auth=Auth(), sdapi=True, start_services=False)
        with TestClient(app, base_url="http://127.0.0.1:7860", raise_server_exceptions=False) as client:
            yield client
    finally:
        services.close()


@pytest.mark.parametrize("route", ["txt2img", "img2img"])
def test_sdapi_answers_a_refused_model_422_with_its_reason(sdapi_client, monkeypatch, route):
    from modules.api import api

    def load_refused(p):
        raise refusal()

    monkeypatch.setattr(api, "process_images", load_refused)
    body = {"prompt": "a cat", "steps": 1, "width": 64, "height": 64}
    if route == "img2img":
        body["init_images"] = ["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="]
    response = sdapi_client.post(f"/sdapi/v1/{route}", json=body)
    assert response.status_code == 422, response.text
    assert response.json() == {"detail": f"the model was not loaded: {REASON}"}


def test_an_unusable_model_stays_a_value_error():
    # callers that caught ValueError (the loader's own fallbacks) still do
    from remi.ui.errors import UnusableModel

    assert isinstance(refusal(), UnusableModel) and isinstance(refusal(), ValueError)


def test_other_failures_stay_a_500_without_their_text(sdapi_client, monkeypatch):
    from modules.api import api

    def broken(p):
        raise ValueError("secret path /home/someone/x")

    monkeypatch.setattr(api, "process_images", broken)
    response = sdapi_client.post("/sdapi/v1/txt2img", json={"prompt": "a cat", "steps": 1})
    assert response.status_code == 500 and "secret" not in response.text


def test_a_webui_job_shows_the_reason_as_its_error(webui, tmp_path):
    state = FakeState()
    with server_app(tmp_path, state=state, executor=StubExecutor(state, error=refusal())) as server:
        events: list = []
        server.services.bus.subscribe(type("R", (), {"send_event": lambda self, event: events.append(event), "send_frame": lambda self, frame: None})())
        created = server.client.post("/api/v2/jobs", json={"tab": "txt2img", "core": {"prompt": "a cat"}}).json()
        assert server.services.queue.wait_idle()
        job = server.client.get(f"/api/v2/jobs/{created['job_id']}").json()
        assert job["status"] == FAILED and job["error"] == f"UnsupportedModelError: {REASON}"
        failed = [event for event in events if isinstance(event, dict) and event["type"] == "job.failed"]
        assert failed and failed[0]["error"] == f"UnsupportedModelError: {REASON}"


def test_v2_model_reload_answers_the_same_sentence(webui, tmp_path, monkeypatch):
    from modules import sd_models

    def load_refused():
        raise refusal()

    monkeypatch.setattr(sd_models, "forge_model_reload", load_refused)
    with server_app(tmp_path) as server:
        response = server.client.post("/api/v2/models/reload", json={"force": True})
    assert response.status_code == 422 and response.json()["detail"] == f"the model was not loaded: {REASON}"


def _svdq_refusal(monkeypatch, kind: str):
    import json
    import sys
    import types

    import torch

    from backend.loader import UnsupportedModelError, refuse_unusable_svdq

    int4 = {"quantization_config": json.dumps({"method": "svdquant", "weight": {"dtype": "int4", "group_size": 64}})}
    fp4 = {"quantization_config": json.dumps({"method": "svdquant", "weight": {"dtype": "fp4_e2m1_all", "group_size": 16}})}

    if kind == "svdq-no-package":
        import modules.launch_utils as launch_utils

        monkeypatch.setattr(launch_utils, "_torch_version", lambda: ("2.14.0", "cu130"))
        monkeypatch.setitem(sys.modules, "nunchaku", None)
        monkeypatch.setitem(sys.modules, "nunchaku.utils", None)
        with pytest.raises(UnsupportedModelError) as exc:
            refuse_unusable_svdq("/models/svdq-int4_r32-z-image-turbo.safetensors", int4)
        return exc.value

    utils = types.ModuleType("nunchaku.utils")
    utils.get_precision = lambda *a, **k: "fp4" if kind == "svdq-int4-flux-on-fp4" else "int4"
    package = types.ModuleType("nunchaku")
    package.utils = utils
    monkeypatch.setitem(sys.modules, "nunchaku", package)
    monkeypatch.setitem(sys.modules, "nunchaku.utils", utils)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: kind != "svdq-no-gpu")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "RTX 5090" if kind == "svdq-int4-flux-on-fp4" else "NVIDIA L4")

    if kind == "svdq-no-gpu":
        with pytest.raises(UnsupportedModelError) as exc:
            refuse_unusable_svdq("/models/svdq-int4_r32-z-image-turbo.safetensors", int4)
        return exc.value
    if kind == "svdq-fp4-gpu":
        with pytest.raises(UnsupportedModelError) as exc:
            refuse_unusable_svdq("/models/svdq-fp4_r32-z-image-turbo.safetensors", fp4)
        return exc.value
    with pytest.raises(UnsupportedModelError) as exc:
        refuse_unusable_svdq("/models/svdq-int4_r32-flux.1-dev.safetensors", int4, flux_engine=True)
    return exc.value


def _loader_refusal(monkeypatch, tmp_path, kind: str):
    import json

    import torch

    from backend import loader

    if kind == "ming-image":
        metadata = {"config": json.dumps({"transformer": {"image_model": "ming_image"}})}
        with pytest.raises(loader.UnsupportedModelError) as exc:
            loader.refuse_unsupported_layouts({"cap_embedder.1.weight": None}, "ming_image_0.2_design_bf16.safetensors", metadata)
        return exc.value
    if kind == "ming-image-dir":
        root = tmp_path / "Ming-Image-0.2-Design"
        (root / "transformer").mkdir(parents=True)
        (root / "transformer" / "config.json").write_text(json.dumps({"alignment_padding_mode": "zero_masked"}), encoding="utf-8")
        with pytest.raises(loader.UnsupportedModelError) as exc:
            loader.refuse_unsupported_diffusers_dir(str(root))
        return exc.value
    if kind == "newbie-image":
        sd = {
            "model.diffusion_model.cap_embedder.0.weight": torch.empty(1, device="meta"),
            "model.diffusion_model.noise_refiner.0.attention.k_norm.weight": torch.empty(1, device="meta"),
            "model.diffusion_model.layers.0.attention.qkv.weight": torch.empty(1, device="meta"),
            "model.diffusion_model.clip_text_pooled_proj.0.weight": torch.empty(1, device="meta"),
            "model.diffusion_model.time_text_embed.1.weight": torch.empty(1, device="meta"),
            "model.diffusion_model.cap_embedder.1.weight": torch.empty(2304, 2560, device="meta"),
        }
        with pytest.raises(loader.UnsupportedModelError) as exc:
            loader.refuse_unsupported_layouts(sd, "newbie.safetensors")
        return exc.value
    if kind == "diffusers-pipeline":
        folder = tmp_path / "Some-Model"
        folder.mkdir(parents=True)
        (folder / "model_index.json").write_text(json.dumps({"_class_name": "SomeUnknownPipeline"}), encoding="utf-8")
        with pytest.raises(loader.UnsupportedModelError) as exc:
            loader.refuse_unsupported_diffusers_dir(str(folder))
        return exc.value
    if kind in ("anima-38b-qwen35-gguf", "anima-38b-qwen35-quantized", "anima-38b-qwen35-mismatch"):
        from backend.nn import anima_qwen35

        class _TinyQwen35(torch.nn.Module):
            def __init__(self, include_head: bool = False):
                super().__init__()
                self.embed_tokens = torch.nn.Embedding(4, 4)
                self.extra_weight = torch.nn.Parameter(torch.zeros(4))

        monkeypatch.setattr(anima_qwen35, "AnimaQwen35", _TinyQwen35)
        monkeypatch.setattr(anima_qwen35, "normalize_qwen35_4b_state_dict", lambda sd: (dict(sd), False))
        monkeypatch.setattr(loader.memory_management, "text_encoder_dtype", lambda **_k: torch.float32)
        if kind == "anima-38b-qwen35-gguf":
            monkeypatch.setattr(loader.utils, "weight_dtype", lambda _sd: "gguf")
            monkeypatch.setattr(loader, "detect_quantization", lambda _sd: None)
            monkeypatch.setattr(loader, "_detect_component_dtype", lambda *_a, **_k: "gguf")
            sd = {"embed_tokens.weight": torch.zeros(4, 4)}
        elif kind == "anima-38b-qwen35-quantized":
            monkeypatch.setattr(loader.utils, "weight_dtype", lambda _sd: torch.float32)
            monkeypatch.setattr(loader, "detect_quantization", lambda _sd: {"layout": "fp8"})
            monkeypatch.setattr(loader, "_detect_component_dtype", lambda *_a, **_k: torch.float32)
            sd = {"embed_tokens.weight": torch.zeros(4, 4)}
        else:
            monkeypatch.setattr(loader.utils, "weight_dtype", lambda _sd: torch.float32)
            monkeypatch.setattr(loader, "detect_quantization", lambda _sd: None)
            monkeypatch.setattr(loader, "_detect_component_dtype", lambda *_a, **_k: torch.float32)
            sd = {"embed_tokens.weight": torch.zeros(4, 4), "bogus.weight": torch.zeros(4)}
        with pytest.raises(loader.UnsupportedModelError) as exc:
            loader._load_anima_qwen35(sd, "AnimaQwen35")
        return exc.value
    if kind == "anima-38b-missing-connector":
        import types

        from backend.nn import anima_connector

        class _TinyAnimaDiT(torch.nn.Module):
            def __init__(self, **_kwargs):
                super().__init__()
                self.anima_v2_connector = object()

        guess = types.SimpleNamespace(
            unet_config={"semantic_connector": {"version": 1}},
            nunchaku=False,
            supported_inference_dtypes=[torch.float32],
        )
        monkeypatch.setattr(loader, "_import_attr", lambda *_a: _TinyAnimaDiT)
        monkeypatch.setattr(loader.memory_management, "get_torch_device", lambda: torch.device("cpu"))
        monkeypatch.setattr(loader.memory_management, "unet_offload_device", lambda: torch.device("cpu"))
        monkeypatch.setattr(loader.memory_management, "unet_dtype", lambda **_k: torch.float32)
        monkeypatch.setattr(loader.memory_management, "inference_cast", lambda **_k: torch.float32)
        monkeypatch.setattr(loader.memory_management, "unet_initial_load_device", lambda **_k: torch.device("cpu"))
        monkeypatch.setattr(anima_connector, "connector_state_keys", lambda _cfg: {"anima_v2_connector.a.weight", "anima_v2_connector.b.weight"})
        sd = {f"dummy.{i}": torch.zeros(1) for i in range(20)}
        with pytest.raises(loader.UnsupportedModelError) as exc:
            loader._load_dit_component(guess, "CosmosTransformer3DModel", sd, torch.float32)
        return exc.value
    return _svdq_refusal(monkeypatch, kind)


def test_unusable_model_preserves_sentence_and_defaults_for_plain_str():
    from backend.loader import UnsupportedModelError
    from remi.ui.errors import UnusableModel
    from remi.ui.sentence import Sentence, error_fields

    plain = UnusableModel("plain refusal")
    assert plain.message == "plain refusal"
    assert str(plain) == "plain refusal"
    assert error_fields(plain.message) == {}

    sent = Sentence("{{name}}: {{model}} checkpoints are not supported yet (see ROADMAP.md)", name="ming.safetensors", model="Ming-Image")
    structured = UnsupportedModelError(sent)
    assert structured.message is sent
    assert str(structured) == "ming.safetensors: Ming-Image checkpoints are not supported yet (see ROADMAP.md)"
    assert error_fields(structured.message) == {
        "template": "{{name}}: {{model}} checkpoints are not supported yet (see ROADMAP.md)",
        "params": {"name": "ming.safetensors", "model": "Ming-Image"},
    }


@pytest.mark.parametrize(
    ("kind", "expected_params"),
    [
        ("ming-image", {"name": "ming_image_0.2_design_bf16.safetensors", "model": "Ming-Image"}),
        ("ming-image-dir", {"name": "Ming-Image-0.2-Design", "model": "Ming-Image"}),
        ("newbie-image", {"name": "newbie.safetensors", "model": "NewBie-Image"}),
        ("svdq-no-package", {"name": "svdq-int4_r32-z-image-turbo.safetensors", "hint": "relaunch with --nunchaku"}),
        ("svdq-no-gpu", {"name": "svdq-int4_r32-z-image-turbo.safetensors"}),
        ("svdq-fp4-gpu", {"name": "svdq-fp4_r32-z-image-turbo.safetensors", "gpu": "NVIDIA L4"}),
        ("svdq-int4-flux-on-fp4", {"name": "svdq-int4_r32-flux.1-dev.safetensors", "gpu": "RTX 5090"}),
        ("diffusers-pipeline", {"name": "Some-Model", "pipeline": "SomeUnknownPipeline"}),
        ("anima-38b-qwen35-gguf", {"count": "1", "keys": "extra_weight"}),
        ("anima-38b-qwen35-quantized", {"count": "1", "keys": "extra_weight"}),
        ("anima-38b-qwen35-mismatch", {"missing": "extra_weight", "unexpected": "bogus.weight"}),
        ("anima-38b-missing-connector", {"count": "2", "keys": "anima_v2_connector.a.weight, anima_v2_connector.b.weight"}),
    ],
)
def test_422_model_load_refusals_emit_localized_error_fields(sdapi_client, webui, tmp_path, monkeypatch, kind, expected_params):
    import json
    import re
    from pathlib import Path

    from modules import sd_models
    from modules.api import api

    error = _loader_refusal(monkeypatch, tmp_path / kind, kind)
    catalog = json.loads((Path(__file__).resolve().parents[1] / "localizations" / "zh_CN.json").read_text(encoding="utf-8"))

    def raise_refusal(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(api, "process_images", raise_refusal)
    sdapi_response = sdapi_client.post("/sdapi/v1/txt2img", json={"prompt": "a cat", "steps": 1, "width": 64, "height": 64})
    assert sdapi_response.status_code == 422, sdapi_response.text

    monkeypatch.setattr(sd_models, "forge_model_reload", raise_refusal)
    with server_app(tmp_path / f"reload-{kind}") as server:
        reload_response = server.client.post("/api/v2/models/reload", json={"force": True})
    assert reload_response.status_code == 422, reload_response.text

    for response in (sdapi_response, reload_response):
        body = response.json()
        assert body["detail"] == f"the model was not loaded: {error}"
        assert isinstance(body.get("template"), str) and body["template"]
        assert isinstance(body.get("params"), dict)
        for key, value in expected_params.items():
            assert body["params"][key] == value
        translated = catalog.get(body["template"])
        assert translated and translated.strip(), f"missing zh_CN.json key: {body['template']!r}"
        assert sorted(re.findall(r"\{\{(\w+)\}\}", translated)) == sorted(re.findall(r"\{\{(\w+)\}\}", body["template"]))


def test_obsolete_zimage_advice_keys_removed_from_zh_cn():
    import json
    from pathlib import Path

    catalog = json.loads((Path(__file__).resolve().parents[1] / "localizations" / "zh_CN.json").read_text(encoding="utf-8"))
    obsolete = (
        "Z-Image Base detected with steps={{steps}}, cfg={{cfg}}: undistilled Z-Image Base typically needs ~25-40 steps and CFG 3.5-5.0 (or use Z-Image-Turbo for 8-step CFG 1.0).",
        "Z-Image-Turbo detected with steps={{steps}}, cfg={{cfg}}: the 8-step distilled Turbo variant works best at ~8 steps with CFG 1.0.",
        "Z-Image: reference images are attached while Z-Image Omni/Edit reference mode is disabled.",
    )
    for key in obsolete:
        assert key not in catalog
