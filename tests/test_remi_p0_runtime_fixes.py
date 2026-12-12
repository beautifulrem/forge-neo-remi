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


def test_remi_1a_merge_patches_refresh_keys_and_node_bool_rejection() -> None:
    from remi import ui

    merged = ui.merge_patches({"__refresh__": {"keys": ["models", "vaes"]}}, {"__refresh__": {"keys": ["vaes", "upscalers"]}})
    assert merged["__refresh__"] == {"keys": ["models", "vaes", "upscalers"]}

    with pytest.raises(ui.SchemaError):
        ui.Number("n", 0, precision=True)
    with pytest.raises(ui.SchemaError):
        ui.Text("t", "", lines=True)


def test_remi_1a_script_errors_filters_by_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from modules import errors as mod_errors
    from remi.jobs.queue import script_errors

    monkeypatch.setattr(mod_errors, "report", lambda *_a, **_kw: None)
    sink: list[dict[str, object]] = []
    with script_errors(sink):
        other = threading.Thread(target=lambda: mod_errors.report("from other thread"))
        other.start()
        other.join()
        mod_errors.report("from owner thread")
    assert len(sink) == 1
    assert sink[0]["values"] == {"error": "from owner thread"}


def test_remi_1a_importers_ndarray_bounds_and_read_metadata_bomb_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import zlib

    from PIL import Image

    from remi import files, image_meta
    from remi.jobs import importers

    empty = base64.b64encode(zlib.compress(b"")).decode()
    with pytest.raises((ValueError, Exception)):
        importers.deserialize_image({"cls": "ndarray", "dtype": "object", "shape": [2, 2], "data": empty})
    with pytest.raises(ValueError):
        importers.deserialize_image({"cls": "ndarray", "dtype": "uint8", "shape": [100_000, 100_000, 3], "data": empty})

    img_path = tmp_path / "sample.png"
    with Image.new("RGB", (8, 8)) as img:
        img.save(img_path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", None)
    monkeypatch.setattr(image_meta, "MAX_IMAGE_PIXELS", 16)
    with pytest.raises(Image.DecompressionBombError):
        image_meta.read_metadata(str(img_path))
    assert files.MAX_UPLOAD_PIXELS > 0


def test_remi_1a_thumbnail_missing_404_and_pup_private_url_blocked(tmp_path: Path) -> None:
    from PIL import Image

    from remi.files import FileError, FileStore
    from remi.prompt_tools import pup
    from remi.prompt_tools.translate import TranslationError

    with FileStore(tmp_path / "files") as store:
        out_img = tmp_path / "out.png"
        with Image.new("RGB", (16, 16)) as img:
            img.save(out_img)
        rec = store.register_output(str(out_img))
        out_img.unlink()
        with pytest.raises(FileError) as err:
            store.thumbnail(rec, 128)
        assert err.value.status == 404

    for bad_url in ("http://127.0.0.1/secret.png", "http://localhost:8080/a.png", "http://169.254.169.254/latest/meta-data/"):
        with pytest.raises(TranslationError) as pup_err:
            pup.prepare_reference_images([bad_url])
        assert pup_err.value.status == 422


def test_remi_1a_workers_busy_and_mlx_safe_output_path(tmp_path: Path) -> None:
    import threading

    from remi.worker.mlx_sidecar import MlxEnvironment, MlxSidecarWorker
    from remi.worker.pool import InProcessWorker
    from remi.worker.protocol import JobEnvelope, WorkerResult

    started = threading.Event()
    release = threading.Event()
    seen_paths: list[Path] = []

    def fake_runner(_env, out_path: Path, _prog, _cancel):
        seen_paths.append(out_path)
        started.set()
        release.wait(timeout=5.0)
        from PIL import Image

        with Image.new("RGB", (4, 4)) as img:
            img.save(out_path)
        return {"infotext": "ok"}

    env = MlxEnvironment(available=True, platform_supported=True)
    mlx = MlxSidecarWorker(env_probe=lambda: env, runner=fake_runner)
    first_res: list[WorkerResult] = []
    t = threading.Thread(target=lambda: first_res.append(mlx.execute(JobEnvelope(job_id="../../escape", seq=1, tab="txt2img", core={}))))
    t.start()
    assert started.wait(timeout=5.0)
    busy_res = mlx.execute(JobEnvelope(job_id="second", seq=2, tab="txt2img", core={}))
    assert busy_res.status == "failed" and "busy" in (busy_res.error or "").lower()
    release.set()
    t.join(timeout=5.0)
    assert first_res[0].status == "completed"
    assert seen_paths[0].name == "output.png"

    ip_started = threading.Event()
    ip_release = threading.Event()

    def slow_exec(envelope: JobEnvelope) -> WorkerResult:
        ip_started.set()
        ip_release.wait(timeout=5.0)
        return WorkerResult(job_id=envelope.job_id, status="completed")

    bridge = types.SimpleNamespace(capabilities=dict, is_busy=lambda: False, interrupt=lambda: None)
    ipw = InProcessWorker(bridge=bridge, executor=slow_exec)
    ip_res: list[WorkerResult] = []
    t2 = threading.Thread(target=lambda: ip_res.append(ipw.execute(JobEnvelope(job_id="j1", seq=1, tab="txt2img", core={}))))
    t2.start()
    assert ip_started.wait(timeout=5.0)
    ip_busy = ipw.execute(JobEnvelope(job_id="j2", seq=2, tab="txt2img", core={}))
    assert ip_busy.status == "failed" and "busy" in (ip_busy.error or "").lower()
    ip_release.set()
    t2.join(timeout=5.0)
    assert ip_res[0].status == "completed"


def test_remi_1b_batch_scan_outputs_bulk_favorites_and_lora_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from PIL import Image

    from remi.files import FileStore
    from remi.jobs import fingerprint
    from remi.prompt_tools.store import PromptToolsStore

    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    for i in range(15):
        with Image.new("RGB", (8, 8)) as img:
            img.save(out_dir / f"img_{i:02d}.png")

    with FileStore(tmp_path / "files") as fstore:
        commits = 0

        def trace(sql: str) -> None:
            nonlocal commits
            if sql.strip().upper().startswith("COMMIT"):
                commits += 1

        fstore._db.set_trace_callback(trace)
        try:
            assert fstore.scan_outputs([out_dir]) == 15
            assert commits <= 2
            assert fstore.scan_outputs([out_dir]) == 0
        finally:
            fstore._db.set_trace_callback(None)

    with PromptToolsStore(tmp_path / "pt.db") as pt_store:
        stmts: list[str] = []
        pt_store._db.set_trace_callback(stmts.append)
        try:
            added = pt_store.import_favorites({"favorites": [{"text": f"prompt {i}", "collection": f"c{i % 3}"} for i in range(30)]})
            assert added == 30
            assert len(stmts) <= 45  # preload + executemany (was ~150+ individual SELECT/INSERTs)
        finally:
            pt_store._db.set_trace_callback(None)

    extra_lora_dir = tmp_path / "extra_loras"
    extra_lora_dir.mkdir()
    (extra_lora_dir / "my_style.safetensors").write_bytes(b"lora")
    walks = 0
    real_walk = os.walk

    def counting_walk(*args, **kwargs):
        nonlocal walks
        walks += 1
        return real_walk(*args, **kwargs)

    from modules import shared

    monkeypatch.setattr(shared.cmd_opts, "lora_dirs", [str(extra_lora_dir)], raising=False)
    monkeypatch.setattr(os, "walk", counting_walk)
    ident = fingerprint._prompt_lora_identities("<lora:my_style:1> <lora:missing_a:1> <lora:missing_b:1>")
    # a tag that resolves to no file poisons the fingerprint: the stage goes uncached
    # instead of keying an output on a network it could not name
    assert ident is None
    ident = fingerprint._prompt_lora_identities("<lora:my_style:1>")
    assert ident is not None and "my_style@" in ident and not ident.startswith("my_style@,")
    assert walks <= 2  # scanned once across all tags, not once per tag


def test_legacy_runtime_4b1_api_progress_extensions_images_styles(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from PIL import Image

    from remi.testing import webui_state

    with webui_state():
        from modules import extensions as mod_ext
        from modules import images as mod_images
        from modules import progress as mod_progress
        from modules import shared, styles
        from modules.api.api import Api
        from modules_forge import main_entry

        monkeypatch.setattr(shared.opts, "enable_pnginfo", True, raising=False)
        monkeypatch.setattr(shared.opts, "jpeg_quality", 80, raising=False)

        # 1. Api.get_script("") returns None & init_script_args does not shift alwayson slots
        api = object.__new__(Api)
        sel_script = SimpleNamespace(args_from=1, args_to=3, alwayson=False, title=lambda: "Sel")
        ao_script = SimpleNamespace(args_from=3, args_to=5, alwayson=True, title=lambda: "AO")
        runner = SimpleNamespace(scripts=[sel_script, ao_script])
        assert api.get_script("", runner) is None
        req = SimpleNamespace(script_args=["only-one"], alwayson_scripts={"AO": {"args": ["a", "b"]}})
        out_args = api.init_script_args(req, [0, "d1", "d2", "d3", "d4"], sel_script, 0, runner)
        assert out_args == [1, "only-one", "d2", "a", "b"]

        # 2. progress.finish_task clears pending_tasks even when start_task never ran
        tid = "task(test-leak)"
        mod_progress.add_task_to_queue(tid)
        assert tid in mod_progress.get_pending_tasks().tasks
        mod_progress.finish_task(tid)
        assert tid not in mod_progress.get_pending_tasks().tasks

        # 3. ExtensionMetadata preserves [Extension] Name & Extension handles metadata=None
        ext_dir = tmp_path / "My-MixedCase-Ext"
        ext_dir.mkdir()
        (ext_dir / "metadata.ini").write_text("[Extension]\nName = Custom_Name\n", encoding="utf-8")
        ext = mod_ext.Extension("My-MixedCase-Ext", str(ext_dir))
        assert ext.canonical_name == "custom_name"

        # 4. images: uppercase .PNG, non-mutating existing_pnginfo, hasprompt with prompt=None
        orig_info = {"existing": "1"}
        png_path = tmp_path / "UPPER.PNG"
        with Image.new("RGB", (8, 8)) as img:
            mod_images.save_image_with_geninfo(img, "prompt text", str(png_path), extension=".PNG", existing_pnginfo=orig_info)
        assert png_path.is_file()
        assert orig_info == {"existing": "1"}
        fg = mod_images.FilenameGenerator(None, 1, None, None)
        assert fg.hasprompt("cat|dog") is None

        # 5. styles short CSV row does not produce None & main_entry.find_files_with_extensions matches .GGUF only
        csv_path = tmp_path / "styles.csv"
        csv_path.write_text("name,prompt,negative_prompt\nshort_row,hello\n", encoding="utf-8")
        db = styles.StyleDatabase([str(csv_path)])
        assert db.styles["short_row"].prompt == "hello"
        assert db.styles["short_row"].negative_prompt == ""

        scan_dir = tmp_path / "models"
        scan_dir.mkdir()
        (scan_dir / "good.GGUF").write_bytes(b"x")
        (scan_dir / "bad_pt").write_bytes(b"x")
        found = main_entry.find_files_with_extensions(scan_dir, ["pt", "gguf"])
        assert "good.GGUF" in found and "bad_pt" not in found


def test_batch_8b_hardening_postproc_encodable_nodes_prompt_tools_and_sysinfo(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from PIL import Image

    from remi import prompt_tools as pt
    from remi.setting_values import encodable
    from remi.testing import webui_state
    from remi.ui import Context
    from remi.ui.nodes import Image as ImageNode

    # 1. Iterative encodable() survives >1500 nesting levels without RecursionError.
    nested: object = "ok"
    for _ in range(1500):
        nested = [nested]
    assert encodable(nested) is True
    bad_nested: object = "bad \ud800"
    for _ in range(1500):
        bad_nested = {"a": bad_nested}
    assert encodable(bad_nested) is False

    # 2. Image.to_arg preserves image.filename across mode conversion.
    rgba = Image.new("RGBA", (4, 4), (1, 2, 3, 255))
    rgba.filename = "uploaded_name.png"
    node = ImageNode("init", mode="RGB")
    ctx = Context(resolve_upload=lambda _node, _id: rgba)
    converted = node.to_arg("up1", ctx)
    assert converted.mode == "RGB" and getattr(converted, "filename", None) == "uploaded_name.png"
    converted.close()

    # 3. PromptTools.forget() detaches finalizer so subsequent GC does not close a live store at the same root.
    class _Svc:
        def __init__(self, root: Path):
            self.root = root
            self.networks = None

    svc1 = _Svc(tmp_path / "pt-root")
    t1 = pt.tools_for(svc1)
    pt.forget(svc1)
    svc2 = _Svc(tmp_path / "pt-root")
    t2 = pt.tools_for(svc2)
    assert t2 is not t1
    del svc1
    import gc

    gc.collect()
    assert str((tmp_path / "pt-root").resolve()) in pt._tools
    pt.forget(svc2)

    # 4. run_extras_named does not double-call shared.state.begin() (preserving early interrupts) & sysinfo.get() handles surrogates.
    with webui_state():
        from modules import postprocessing, shared, shared_state, sysinfo
        from remi.core import JobContext
        from remi.server.testing import server_app

        monkeypatch.setattr(shared, "state", shared_state.State())
        begins: list[str] = []
        orig_begin = shared.state.begin
        monkeypatch.setattr(shared.state, "begin", lambda job="", **kw: (begins.append(job), orig_begin(job=job, **kw))[1])
        monkeypatch.setattr(postprocessing.scripts, "scripts_postproc", SimpleNamespace(run=lambda *a, **kw: None, scripts=[]))
        monkeypatch.setattr(
            "remi.core.tabs.processing_args",
            lambda tab, core, scripts, ctx: (
                {"mode": 0, "image": Image.new("RGB", (4, 4)), "image_batch": [], "input_dir": "", "output_dir": "", "show_extras_results": True, "video_input": None},
                [],
            ),
        )
        job = JobContext(on_begin=lambda: shared.state.interrupt())
        outs, _info = postprocessing.run_extras_named({}, {}, job=job, save_output=False)
        assert len(begins) == 1 and outs == [] and job.interrupted is True

        # sysinfo.get() falls back cleanly to ensure_ascii=True when a setting contains a lone surrogate.
        monkeypatch.setattr(sysinfo, "get_dict", lambda: {"Checksum": sysinfo.checksum_token, "bad": "hi \ud800"})
        info_text = sysinfo.get()
        assert sysinfo.check(info_text) is True

        # PUT /api/v2/prompt-tools/translation-key respects --freeze-specific-settings.
        with server_app(tmp_path / "srv") as server:
            monkeypatch.setattr(shared.cmd_opts, "freeze_specific_settings", "prompt_tools_translation_provider", raising=False)
            resp = server.client.put("/api/v2/prompt-tools/translation-key", json={"key": "secret"})
            assert resp.status_code == 409 and resp.json()["template"] == "this setting is frozen"


def test_batch_11a_sysinfo_queue_fingerprint_net_and_reliability_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Batch 11A regression tests: sysinfo git, cross-thread script_errors, fingerprint LoRA traversal,
    CheckpointHasher serialization, fetch_public_bytes trust_env, launch_utils builtin filter,
    encode_image_bytes non-RGB modes, STATE_ID_RE NUL rejection, and Services housekeeping join."""
    import json
    import os
    import stat
    import subprocess
    import threading
    import time

    from PIL import Image

    from modules import launch_utils, sysinfo
    from remi import extensions_admin, net
    from remi.files import FileStore
    from remi.image_meta import encode_image_bytes
    from remi.jobs import fingerprint as fp
    from remi.jobs.queue import JobQueue, JobResult, JobStore, Submission
    from remi.realtime import EventBus
    from remi.server.routes.admin import CheckpointHasher
    from remi.server.services import Services

    # 1. sysinfo.run_git works without TypeError and get_info_from_repo_path tolerates missing origin remote.
    repo = tmp_path / "gitrepo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    assert sysinfo.run_git(repo, "status") is not None
    assert "unexpected keyword argument" not in (sysinfo.run_git(repo, "status") or "")
    info = sysinfo.get_info_from_repo_path(repo)
    assert info["remote"] is None

    # 2. JobQueue captures modules.errors.report() when dispatch executes on a different thread.
    import modules.errors as mod_errors

    def _cross_thread_dispatch(fn, *args, **kwargs):
        box: list[object] = []
        exc: list[BaseException] = []

        def _run():
            try:
                box.append(fn(*args, **kwargs))
            except BaseException as e:
                exc.append(e)

        t = threading.Thread(target=_run)
        t.start()
        t.join(timeout=5)
        if exc:
            raise exc[0]
        return box[0]

    def _exec(_job, _ctx):
        mod_errors.report("Error running process: /ext/demo.py", exc_info=False)
        return JobResult()

    store = JobStore(tmp_path / "jobs.db")
    files = FileStore(tmp_path / "files")
    bus = EventBus()
    q = JobQueue(
        store,
        files,
        bus,
        executor=_exec,
        dispatch=_cross_thread_dispatch,
        lock=threading.Lock(),
        validate=lambda *a: None,
        hash_layout=lambda _tab: "h",
        state=lambda: types.SimpleNamespace(interrupted=False, skipped=False, stopping_generation=False, job_count=0, job_no=0, sampling_step=0, sampling_steps=0, id_live_preview=0, current_image=None),
    )
    q.start()
    try:
        job = q.submit(Submission(tab="txt2img", core={}, scripts={}))[0]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = store.get(job.id)
            if cur and cur.status == "completed":
                break
            time.sleep(0.02)
        done = store.get(job.id)
        assert done is not None and done.status == "completed"
        assert any("demo.py" in str(w.get("values", {}).get("script", "")) for w in done.meta.get("warnings", ()))
    finally:
        q.stop()
        files.close()
        store.close()

    # 3. Prompt LoRA tags never probe arbitrary paths or os.walk("/"); _find_in_dirs enforces containment.
    walked: list[str] = []
    monkeypatch.setattr(fp, "_lora_search_dirs", list)
    orig_walk = os.walk
    monkeypatch.setattr(os, "walk", lambda p, *a, **kw: (walked.append(str(p)), orig_walk(p, *a, **kw))[1])
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    assert fp._resolve_lora_identity(str(secret)) is None
    assert fp._resolve_lora_identity(str(tmp_path)) is None
    assert fp._prompt_lora_identities("<lora:/:1> <lora:../secret.txt:1>") is None
    assert walked == []
    root = tmp_path / "root"
    root.mkdir()
    assert fp._find_in_dirs("../secret.txt", [str(root)]) is None

    # 4. CheckpointHasher serializes calculate_shorthash across threads (no overlapping mutations).
    in_critical = 0
    overlapped = False

    class _Ckpt:
        def __init__(self, name: str):
            self.name = name

        def calculate_shorthash(self):
            nonlocal in_critical, overlapped
            in_critical += 1
            if in_critical > 1:
                overlapped = True
            time.sleep(0.02)
            in_critical -= 1

    hasher = CheckpointHasher()
    hasher.start(threads=4, checkpoints=[_Ckpt(f"m{i}") for i in range(8)])
    deadline = time.monotonic() + 5.0
    while hasher.status()["running"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert hasher.status()["done"] == 8 and hasher.status()["failed"] == [] and not overlapped

    # 5. fetch_public_bytes disables requests Session.trust_env when using default requests.get.
    import requests

    seen_trust_env: list[bool] = []

    class _FakeResp:
        is_redirect = False
        headers: dict[str, str] = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024):
            yield b"ok"

    def _fake_session_get(self, url, **kwargs):
        seen_trust_env.append(self.trust_env)
        return _FakeResp()

    monkeypatch.setattr(requests.Session, "get", _fake_session_get)
    data, err = net.fetch_public_bytes(
        "https://example.com/a.png",
        {"example.com"},
        headers={},
        max_bytes=1024,
        resolve_fn=lambda _h: ["93.184.216.34"],
        getter=requests.get,
    )
    assert err is None and data == b"ok" and seen_trust_env == [False]

    # 6. launch_utils.list_extensions_builtin keeps built-ins when disable_all_extensions == "extra".
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"disable_all_extensions": "extra"}), encoding="utf-8")
    ext_dir = tmp_path / "ext"
    builtin_dir = tmp_path / "ext_builtin"
    (ext_dir / "user_ext").mkdir(parents=True)
    (builtin_dir / "core_ext").mkdir(parents=True)
    monkeypatch.setattr(launch_utils, "extensions_dir", str(ext_dir))
    monkeypatch.setattr(launch_utils, "extensions_builtin_dir", str(builtin_dir))
    monkeypatch.setattr(launch_utils.args, "disable_extra_extensions", False, raising=False)
    monkeypatch.setattr(launch_utils.args, "disable_all_extensions", False, raising=False)
    assert launch_utils.list_extensions(str(cfg)) == []
    assert launch_utils.list_extensions_builtin(str(cfg)) == ["core_ext"]

    # 7. encode_image_bytes handles LA, 1, I;16 for JPEG and WebP cleanly; STATE_ID_RE blocks NUL; _make_writable keeps dir +rx.
    for mode in ("LA", "1", "I;16"):
        im = Image.new(mode, (8, 8))
        assert len(encode_image_bytes(im, "jpeg", with_metadata=False)) > 0
        assert len(encode_image_bytes(im, "webp", with_metadata=False)) > 0
    assert extensions_admin.STATE_ID_RE.match("a\x00b.json") is None
    assert extensions_admin._read_state_file("a\x00b.json") is None
    ro_dir = tmp_path / "ro_dir"
    ro_dir.mkdir()
    os.chmod(ro_dir, 0o555)
    try:
        extensions_admin._make_writable(lambda _p: None, str(ro_dir), None)
        mode = stat.S_IMODE(os.stat(ro_dir).st_mode)
        assert (mode & stat.S_IRUSR) and (mode & stat.S_IXUSR) and (mode & stat.S_IWUSR)
    finally:
        os.chmod(ro_dir, 0o755)

    # 8. Services.close() joins an in-flight housekeeping thread before closing SQLite stores.
    started_hk = threading.Event()
    finish_hk = threading.Event()
    hk_finished_before_close = False
    svc = Services.create(tmp_path / "svc", realtime=False, housekeeping=True)
    orig_close = svc.files.close

    def _slow_hk():
        started_hk.set()
        finish_hk.wait(timeout=2.0)

    def _checked_close():
        nonlocal hk_finished_before_close
        hk_finished_before_close = svc._housekeeping_thread is None
        orig_close()

    monkeypatch.setattr(svc, "housekeeping", _slow_hk)
    monkeypatch.setattr(svc.files, "close", _checked_close)
    svc.start()
    assert started_hk.wait(timeout=2.0)
    threading.Timer(0.05, finish_hk.set).start()
    svc.close()
    assert hk_finished_before_close is True


def test_batch_11b_pause_total_tqdm_and_screw_yolo_thread_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """pause_total_tqdm never clears opts.data or reverts concurrent user setting writes;
    ADetailer screw_yolo keeps _ORIG_MAKEDIRS/_ORIG_MKDIR callable after exit."""
    import importlib.util

    from modules import shared

    fake_opts = types.SimpleNamespace(data={"multiple_tqdm": True, "cfg_default": 5})
    monkeypatch.setattr(shared, "opts", fake_opts)
    with shared.pause_total_tqdm():
        assert fake_opts.data["multiple_tqdm"] is False
        # Concurrent setting change during pass must survive exit.
        fake_opts.data["cfg_default"] = 7
        fake_opts.data["new_key"] = "kept"
    assert fake_opts.data["multiple_tqdm"] is True
    assert fake_opts.data["cfg_default"] == 7
    assert fake_opts.data["new_key"] == "kept"

    # ADetailer screw_yolo never resets _ORIG_MAKEDIRS/_ORIG_MKDIR to None.
    ultra_path = Path(__file__).resolve().parents[1] / "extensions-builtin/ADetailer-Neo/lib_adetailer/detection/ultralytics.py"
    assert "_ORIG_MAKEDIRS = None" not in ultra_path.read_text(encoding="utf-8")
    assert importlib.util.find_spec("modules.shared") is not None




