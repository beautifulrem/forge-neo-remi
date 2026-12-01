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


def _wan(in_dim=16, out_dim=16, *, prefix="", i2v=False, extra=()):
    sd = {
        prefix + "head.modulation": torch.zeros(1, 2, 8),
        prefix + "head.head.weight": torch.zeros(out_dim * 4, 8),
        prefix + "patch_embedding.weight": torch.zeros(8, in_dim, 1, 2, 2),
        prefix + "blocks.0.ffn.0.weight": torch.zeros(16, 8),
    }
    if i2v:
        sd[prefix + "img_emb.proj.0.bias"] = torch.zeros(8)
    sd.update({prefix + key: torch.zeros(1) for key in extra})
    return sd


# Wan variants the detection reads as plain Wan 2.1 / 2.2 (a 14B with the wrong VAE, or the extra blocks
# dropped): refused by name until supported (ROADMAP.md)
@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize(
    ("sd_kwargs", "name"),
    [
        ({"in_dim": 48, "out_dim": 48}, "Wan 2.2 TI2V-5B"),
        ({"in_dim": 100, "out_dim": 48}, "Wan 2.2 TI2V-5B"),  # the 5B Fun Control / Inpaint
        ({"in_dim": 48, "i2v": True}, "Wan Fun Control"),
        ({"in_dim": 52}, "Wan Fun Control"),
        ({"extra": ("vace_blocks.0.after_proj.weight", "vace_patch_embedding.weight")}, "Wan VACE"),
        ({"in_dim": 36, "i2v": True, "extra": ("control_adapter.conv.weight",)}, "Wan Fun Camera"),
    ],
)
def test_unsupported_wan_variants_are_refused_by_name(prefix, sd_kwargs, name):
    with pytest.raises(loader.UnsupportedModelError, match=f"wan_x.safetensors: {name} checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(_wan(prefix=prefix, **sd_kwargs), "models/wan_x.safetensors")


@pytest.mark.parametrize("sd_kwargs", [{}, {"in_dim": 36, "i2v": True}, {"in_dim": 36}])  # T2V, I2V / FLF2V / Fun InP, 2.2 I2V
def test_supported_wan_layouts_pass(sd_kwargs):
    loader.refuse_unsupported_layouts(_wan(**sd_kwargs), "wan.safetensors")


def test_a_wan_tensor_without_a_readable_shape_is_not_refused():
    sd = _wan()
    sd["patch_embedding.weight"] = object()  # a quantized tensor whose shape is not exposed
    sd["head.head.weight"] = object()
    loader.refuse_unsupported_layouts(sd, "wan_q.gguf")


def _flux_style(width, prefix="", extra=()):
    keys = ("double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight", "img_in.weight", *extra)
    sd = {prefix + key: torch.zeros(1, 1) for key in keys}
    sd[prefix + "txt_in.weight"] = torch.zeros(4, width)
    return sd


# key layout and txt_in width of Comfy-Org/LongCat-Image and Comfy-Org/Ovis-Image
@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
@pytest.mark.parametrize(("width", "name"), [(3584, "LongCat-Image"), (2048, "Ovis-Image")])
def test_flux_style_models_with_another_text_encoder_are_refused_by_name(prefix, width, name):
    with pytest.raises(loader.UnsupportedModelError, match=f"longcat_x.safetensors: {name} checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(_flux_style(width, prefix), "models/longcat_x.safetensors")


@pytest.mark.parametrize(
    "sd",
    [
        _flux_style(4096),  # FLUX.1 dev / schnell / Kontext / Fill
        _flux_style(1),  # an NF4 FLUX.1 file: txt_in packed
        _flux_style(2048, extra=("distilled_guidance_layer.norms.0.scale",)),  # Chroma-like
        _flux_style(2048, extra=("double_stream_modulation_img.lin.weight",)),  # FLUX.2-like
    ],
)
def test_flux_layouts_remi_runs_pass(sd):
    loader.refuse_unsupported_layouts(sd, "flux.safetensors")


def test_a_flux_txt_in_without_a_readable_shape_is_not_refused():
    sd = _flux_style(3584)
    sd["txt_in.weight"] = object()
    loader.refuse_unsupported_layouts(sd, "flux_q.gguf")


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_chroma_radiance_is_refused_by_name(prefix):
    # lodestones/Chroma1-Radiance: Chroma's blocks and distilled guidance, nerf_* in place of img_in
    sd = _flux_style(4096, prefix, extra=("distilled_guidance_layer.norms.0.scale", "nerf_image_embedder.embedder.0.weight", "img_in_patch.weight"))
    del sd[prefix + "img_in.weight"]
    with pytest.raises(loader.UnsupportedModelError, match=r"radiance\.safetensors: Chroma1-Radiance checkpoints are not supported yet"):
        loader.refuse_unsupported_layouts(sd, "radiance.safetensors")


def test_an_anima_dit_without_its_llm_adapter_is_refused():
    # Cosmos-Predict2 2B has Anima's DiT keys and no llm_adapter
    with pytest.raises(loader.UnsupportedModelError, match=r"cosmos_predict2_2b\.safetensors: no Anima LLM adapter.*Cosmos-Predict2"):
        loader.refuse_anima_without_adapter({"qwen3_06b.transformer.model.norm.weight": None}, "models/cosmos_predict2_2b.safetensors")
    loader.refuse_anima_without_adapter({"llm_adapter.embed.weight": None}, "anima.safetensors")
