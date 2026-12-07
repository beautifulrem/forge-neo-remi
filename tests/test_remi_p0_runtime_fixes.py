"""Regression tests for P0 runtime, memory, cache, and loader fixes."""

from __future__ import annotations

import types
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import safetensors
import safetensors.torch
import torch


def test_patch_basic_preserves_valid_file_on_oom_and_runtime_errors(tmp_path: Path) -> None:
    from modules_forge.patch_basic import build_loaded

    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"valid checkpoint bytes")

    fake_mod = types.SimpleNamespace(__name__="fake_torch")

    def failing_loader(path: str, **_kwargs):
        raise RuntimeError("CUDA out of memory")

    fake_mod.load_file = failing_loader
    build_loaded(fake_mod, "load_file")

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        fake_mod.load_file(str(ckpt))

    assert ckpt.exists()
    assert not ckpt.with_name("model.safetensors.corrupted").exists()


def test_patch_basic_renames_on_genuine_corrupt_file_error(tmp_path: Path) -> None:
    from modules_forge.patch_basic import build_loaded

    ckpt = tmp_path / "broken.pt"
    ckpt.write_bytes(b"truncated")

    fake_mod = types.SimpleNamespace(__name__="fake_torch")

    def corrupt_loader(path: str):
        raise zipfile.BadZipFile("File is not a zip file")

    fake_mod.load = corrupt_loader
    build_loaded(fake_mod, "load")

    with pytest.raises(BufferError, match="Failed to load model"):
        fake_mod.load(str(ckpt))

    assert not ckpt.exists()
    assert ckpt.with_name("broken.pt.corrupted").exists()


def test_unload_model_detaches_loaded_model_and_cleanup_gc_clears_all_dead() -> None:
    from backend import memory_management

    patcher = MagicMock()
    lm = MagicMock()
    lm.model = patcher

    saved = list(memory_management.current_loaded_models)
    try:
        memory_management.current_loaded_models[:] = [lm]
        assert memory_management.unload_model(patcher) is True
        lm.model_unload.assert_called_once()
        assert memory_management.current_loaded_models == []
        assert memory_management.unload_model(patcher) is False

        # cleanup_models_gc must remove ALL matching dead models in one pass, not stop at first
        real_a, real_b = object(), object()
        t_a = types.SimpleNamespace(model=real_a)
        t_b = types.SimpleNamespace(model=real_b)
        dead_a = MagicMock()
        dead_a.is_dead.return_value = True
        dead_a.real_model.return_value = real_a
        dead_b = MagicMock()
        dead_b.is_dead.return_value = True
        dead_b.real_model.return_value = real_b
        memory_management.current_loaded_models[:] = [dead_a, dead_b]
        memory_management.cleanup_models_gc(target=[t_a, t_b])
        assert memory_management.current_loaded_models == []
    finally:
        memory_management.current_loaded_models[:] = saved


def test_dit_control_patch_reads_metadata_without_reloading_tensors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.nn.dit_control_patch as dcp

    ckpt = tmp_path / "union.safetensors"
    safetensors.torch.save_file({"control_blocks.0.weight": torch.zeros(1)}, str(ckpt), metadata={"format": "pt", "test_key": "ok"})

    # Ensure load_file is NOT invoked when reading header metadata
    def forbid_load_file(*_a, **_kw):
        raise AssertionError("safetensors.torch.load_file must not be called for metadata")

    monkeypatch.setattr(safetensors.torch, "load_file", forbid_load_file)

    captured: dict[str, object] = {}

    def fake_from_sd(sd, metadata=None):
        captured["metadata"] = metadata
        m = MagicMock()
        m.family = "qwen21"
        return m

    monkeypatch.setattr(dcp, "detect_dit_control_family", lambda _sd: "qwen21")
    monkeypatch.setattr(dcp.Qwen21FunControlNet, "from_state_dict", staticmethod(fake_from_sd))

    patcher = dcp.DiTControlNetUnionPatcher.try_build_from_state_dict({"k": torch.zeros(1)}, str(ckpt))
    assert patcher is not None
    assert captured["metadata"] == {"format": "pt", "test_key": "ok"}


def test_fibo2_reference_cache_distinguishes_flipped_images() -> None:
    from backend.diffusion_engine.fibo import Fibo2

    img_a = torch.arange(3 * 4 * 4, dtype=torch.float32).reshape(1, 4, 4, 3) / 48.0
    img_b = torch.flip(img_a, dims=[2])  # identical shape, sum, and std!
    assert torch.isclose(img_a.sum(), img_b.sum())
    assert torch.isclose(img_a.std(), img_b.std())

    key_a = Fibo2._vision_cache_key([img_a])
    key_b = Fibo2._vision_cache_key([img_b])
    assert key_a != key_b


def test_qwen_image_clip_target_handles_transformer_prefix() -> None:
    from huggingface_guess.model_list import QwenImage

    q = QwenImage({})
    sd = {
        "text_encoders.qwen25_7b.transformer.model.embed_tokens.weight": torch.zeros(1),
        "text_encoders.qwen25_7b.logit_scale": torch.zeros(1),
    }
    assert q.clip_target(sd) == {"qwen25_7b.transformer": "text_encoder"}
    assert "text_encoders.qwen25_7b.logit_scale" not in sd


def test_path_is_parent_rejects_sibling_prefix(tmp_path: Path) -> None:
    from modules.extra_networks_pages import path_is_parent

    parent = tmp_path / "lora"
    sibling = tmp_path / "lora-evil" / "bad.safetensors"
    child = parent / "good.safetensors"
    assert path_is_parent(str(parent), str(child)) is True
    assert path_is_parent(str(parent), str(sibling)) is False


def test_recipe_list_caps_query_terms_against_sqlite_var_limit(tmp_path: Path) -> None:
    from remi.recipes import RecipeStore

    store = RecipeStore(tmp_path / "recipes.sqlite")
    try:
        store.create("Test Recipe", description="alpha beta")
        long_query = " ".join(f"w{i}" for i in range(300))
        # Must not raise sqlite3.OperationalError: too many SQL variables
        assert store.list(query=long_query) == []
    finally:
        store.close()


def test_mflux_command_passes_model_as_single_option_token() -> None:
    from remi.worker.mlx_sidecar import build_mflux_command
    from remi.worker.protocol import JobEnvelope

    cmd = build_mflux_command(JobEnvelope(job_id="m1", seq=1, tab="txt2img", core={"prompt": "hi"}, model_checkpoint="--inject"), Path("out.png"))
    assert "--model=--inject" in cmd
    assert "--inject" not in cmd


def test_semver_comparison_operators_follow_semver_precedence() -> None:
    from remi.ui.version import SemVer

    assert SemVer(1, 0, 0, "alpha") < SemVer(1, 0, 0)
    assert SemVer(1, 0, 0, "rc.9") < SemVer(1, 0, 0, "rc.10")
    assert SemVer(1, 0, 0) > SemVer(1, 0, 0, "rc.10")
    assert SemVer(1, 0, 0, "alpha") <= SemVer(1, 0, 0, "alpha")
    assert SemVer(1, 0, 0) >= SemVer(1, 0, 0, "beta")


def test_extra_page_provider_does_not_leak_pages() -> None:
    import gc
    import weakref

    from remi.networks import ExtraPageProvider

    class _DummyPage:
        title = "Custom"
        name = "custom"
        extra_networks_tabname = "custom"

    page = _DummyPage()
    ref = weakref.ref(page)
    adapter = ExtraPageProvider.for_page(page)
    assert ExtraPageProvider.for_page(page) is adapter
    del adapter, page
    gc.collect()
    assert ref() is None


def test_read_chants_rejects_bool_color(tmp_path: Path) -> None:
    import json

    from remi.prompt_tools.sources import read_chants

    p = tmp_path / "chants.json"
    p.write_text(json.dumps([{"name": "c", "content": "a", "color": True}, {"name": "d", "content": "b", "color": 2}]), encoding="utf-8")
    chants = read_chants(str(p))
    assert [c.color for c in chants] == [None, 2]


def test_auth_revoke_creates_file_with_private_permissions(tmp_path: Path) -> None:
    import os
    import stat

    from remi.server.auth import Auth

    revoked = tmp_path / "revoked.json"
    auth = Auth({"alice": "secret"}, secret=b"x" * 32, revoked_path=revoked)
    token = auth.issue("alice")
    auth.revoke(token)
    assert revoked.exists()
    if os.name != "nt":
        assert stat.S_IMODE(revoked.stat().st_mode) == 0o600


def test_sysinfo_set_config_does_not_double_set_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from remi.testing import webui_state

    with webui_state():
        from modules import sd_models, shared, sysinfo
        from modules_forge import main_entry

        opts_calls: list[tuple[str, object]] = []
        monkeypatch.setattr(sd_models, "checkpoint_aliases", {"ckpt.safetensors": object()})
        monkeypatch.setattr(main_entry, "checkpoint_change", lambda *a, **kw: True)
        monkeypatch.setattr(main_entry, "refresh_model_loading_parameters", lambda **_kw: None)
        monkeypatch.setattr(shared, "opts", types.SimpleNamespace(data={}, set=lambda k, v, **_kw: opts_calls.append((k, v)), save=lambda *_a: None))

        sysinfo.set_config({"sd_model_checkpoint": "ckpt.safetensors"}, save_config=False)
        assert opts_calls == []


def test_sysinfo_git_status_uses_given_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from modules import sysinfo

    (tmp_path / ".git").mkdir()
    seen: list[object] = []
    monkeypatch.setattr(sysinfo, "run_git", lambda path, *args: seen.append((path, args)) or "ok")
    assert sysinfo.git_status(tmp_path) == "ok"
    assert seen == [(tmp_path, ("status",))]


def test_degrid_handles_1px_image() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("remi_test_degrid", Path(__file__).resolve().parents[1] / "scripts" / "degrid.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    img = torch.zeros((1, 1, 3), dtype=torch.float32)
    out = mod.degrid(img, 0.0)
    assert out.shape == (1, 1, 3)


def test_processed_extra_images_list_not_shared(monkeypatch: pytest.MonkeyPatch) -> None:
    from remi.testing import webui_state

    with webui_state():
        from modules import processing

        monkeypatch.setattr(processing, "state", types.SimpleNamespace(job_timestamp="20260101"))
        p = processing.StableDiffusionProcessingTxt2Img()
        a = processing.Processed(p, [])
        b = processing.Processed(p, [])
        a.extra_images.append("sentinel")
        assert b.extra_images == []


def test_openpose_has_no_matplotlib_import_and_draws_handpose() -> None:
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    for name in ("util.py", "body.py", "hand.py"):
        src = (root / "extensions-builtin/forge_legacy_preprocessors/annotator/openpose" / name).read_text(encoding="utf-8")
        assert "import matplotlib" not in src

    import sys

    ext_dir = str(root / "extensions-builtin/forge_legacy_preprocessors")
    if ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    from annotator.openpose.types import Keypoint
    from annotator.openpose.util import draw_handpose

    canvas = np.zeros((64, 64, 3), dtype=np.uint8)
    kps = [Keypoint(0.2 + 0.02 * i, 0.2 + 0.02 * i, 1.0, i) for i in range(21)]
    out = draw_handpose(canvas, kps)
    assert out.shape == (64, 64, 3) and int(out.sum()) > 0


def test_anime_face_segment_palette_vectorized_matches_original() -> None:
    import sys

    import numpy as np

    root = Path(__file__).resolve().parents[1]
    ext_dir = str(root / "extensions-builtin/forge_legacy_preprocessors")
    if ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    from annotator.anime_face_segment import _PALETTE_ARR, PALETTE

    rng = np.random.default_rng(42)
    seg = rng.standard_normal((7, 16, 16)).astype(np.float32)
    fast = _PALETTE_ARR[seg.argmax(axis=0)]
    ref = np.array([[PALETTE[int(np.argmax(seg[:, y, x]))] for x in range(16)] for y in range(16)], dtype=np.uint8)
    assert np.array_equal(fast, ref)


def test_adetailer_sort_bboxes_reorders_confidences() -> None:
    import sys

    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    ext_dir = str(root / "extensions-builtin/ADetailer-Neo")
    if ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    from lib_adetailer.detection.common import PredictOutput
    from lib_adetailer.mask import SortBy, sort_bboxes

    pred = PredictOutput(
        bboxes=[[50, 0, 60, 10], [10, 0, 20, 10]],
        masks=[Image.new("L", (64, 64), 1), Image.new("L", (64, 64), 2)],
        confidences=[0.2, 0.9],
        preview=Image.new("RGB", (64, 64)),
    )
    out = sort_bboxes(pred, SortBy.LEFT_TO_RIGHT)
    assert out.bboxes[0] == [10, 0, 20, 10]
    assert out.confidences == [0.9, 0.2]


def test_ipadapter_image_add_noise_preserves_global_rng() -> None:
    import sys

    root = Path(__file__).resolve().parents[1]
    ext_dir = str(root / "extensions-builtin/sd_forge_ipadapter")
    if ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    from lib_ipadapter.IPAdapterPlus import image_add_noise

    torch.manual_seed(12345)
    expected_next = torch.rand(4)
    torch.manual_seed(12345)
    img = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
    _ = image_add_noise(img, 0.5)
    actual_next = torch.rand(4)
    assert torch.equal(expected_next, actual_next)



