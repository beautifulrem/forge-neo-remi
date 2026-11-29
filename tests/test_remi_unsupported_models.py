"""Checkpoints the WebUI recognises but cannot run fail with their name, not with a
KeyError from the converter their keys resemble. Bria Fibo 2.0, which looks like Z-Image,
now loads (tests/test_remi_fibo2.py); an unknown Diffusers pipeline is still refused by name."""

from __future__ import annotations

import json

import pytest
import safetensors.torch
import torch

from backend import loader

# a few keys of the released Fibo 2.0 layout (Comfy-Org/Fibo-2.0, diffusers BriaFibo2Transformer2DModel)
FIBO2_KEYS = ("x_embedder.weight", "noise_refiner.0.attention.qkv.weight", "noise_refiner.0.attention.norm_k.weight", "perceiver.latent_queries", "perceiver.layers.0.cross_attention.to_kv.weight", "layers.0.attention.qkv.weight")


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_released_fibo2_single_file_is_not_refused(tmp_path, prefix):
    sd = {prefix + key: torch.zeros(2, 2) for key in FIBO2_KEYS}
    loader.refuse_unsupported_layouts(sd, "fibo2_edit_turbo.safetensors")
    assert loader._UNSUPPORTED_LAYOUTS == ()


def test_unknown_diffusers_pipeline_folder_is_named(tmp_path):
    folder = tmp_path / "Some-Model"
    (folder / "transformer").mkdir(parents=True)
    (folder / "model_index.json").write_text(json.dumps({"_class_name": "SomeUnknownPipeline", "transformer": ["diffusers", "SomeUnknownTransformer2DModel"]}), encoding="utf-8")
    (folder / "transformer" / "config.json").write_text(json.dumps({"_class_name": "SomeUnknownTransformer2DModel"}), encoding="utf-8")
    safetensors.torch.save_file({"x_embedder.weight": torch.zeros(2, 2)}, str(folder / "transformer" / "diffusion_pytorch_model.safetensors"))
    with pytest.raises(loader.UnsupportedModelError, match="Diffusers pipeline SomeUnknownPipeline is not supported"):
        loader.split_state_dict(str(folder))


def test_a_folder_without_a_pipeline_is_refused_by_name(tmp_path):
    with pytest.raises(loader.UnsupportedModelError, match="not a model folder"):
        loader.split_state_dict(str(tmp_path))


def test_other_layouts_pass_the_check():
    loader.refuse_unsupported_layouts({"noise_refiner.0.attention.norm_k.weight": None, "x_embedder.weight": None}, "z_image.safetensors")  # Z-Image


def test_a_broken_capability_extension_is_logged_not_silent(monkeypatch, caplog):
    import importlib

    from backend.nn import model_capabilities

    def broken(name, *args, **kwargs):
        if name == "backend.nn.dit_capabilities_ext":
            raise ImportError("cannot import name 'gone' from 'backend.nn.fibo'")
        return importlib.import_module(name, *args, **kwargs)

    monkeypatch.setattr(model_capabilities.importlib, "import_module", broken)
    with caplog.at_level("ERROR"):
        assert model_capabilities.ensure_ext_capabilities_loaded(force=True) is False
    assert "DiT capability extensions failed to import" in caplog.text


def test_folder_scan_registers_the_extended_families_itself(tmp_path, monkeypatch):
    """sd_models.list_models asks is_diffusers_checkpoint_dir before any script may have
    imported dit_capabilities_ext (the compile extension did, when enabled)."""

    from backend.nn import dit_registry, model_capabilities

    calls = []
    monkeypatch.setattr(model_capabilities, "ensure_ext_capabilities_loaded", lambda **_: calls.append(True) or True)
    assert dit_registry.is_diffusers_checkpoint_dir(tmp_path) is False
    assert dit_registry.diffusers_checkpoint_info(tmp_path) == (None, None)
    assert len(calls) == 2
