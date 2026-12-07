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
