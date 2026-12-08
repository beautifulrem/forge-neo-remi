"""Stable Diffusion 3 / 3.5 (Remi): the MMDiT-X network against Diffusers' ``SD3Transformer2DModel``
(SD3 Medium's plain blocks, 3.5's q/k norms and Medium's dual attention), its skip layers against
Diffusers' ``skip_layers``; detection of the four releases next to the other families; the
Diffusers conversions, the LoRA names, the text conditioning, Skip Layer Guidance, and the short
hooks in upstream files (upstream removed SD3 in 850b242e8: each hook is pinned here)."""

from __future__ import annotations

import json
import pathlib

import pytest
import safetensors.torch
import torch

from backend import operations
from backend.nn.mmditx import MMDiTX
from backend.nn.sd3 import (
    convert_diffusers_sd3_transformer,
    detect_sd3_variant,
    is_diffusers_sd3_transformer,
    is_sd3_diffusers_dir,
    is_sd3_state_dict,
    load_sd3_diffusers_dir,
    sd3_lora_key_map,
    sd3_slg_post_cfg,
    sd3_unet_config,
)

# 2 heads of 64 (native SD3 ties the width to the depth: 64 per head, ``depth`` heads)
TINY = {"sample_size": 8, "patch_size": 2, "in_channels": 4, "num_layers": 2, "attention_head_dim": 64, "num_attention_heads": 2, "joint_attention_dim": 24, "caption_projection_dim": 128, "pooled_projection_dim": 12, "out_channels": 4, "pos_embed_max_size": 8}
REPO = pathlib.Path(__file__).resolve().parents[1]
LAYOUTS = {
    "sd3-medium": {},
    "sd3.5-large": {"qk_norm": "rms_norm"},
    "sd3.5-medium": {"qk_norm": "rms_norm", "dual_attention_layers": (0,)},
}


def _reference(layout: str, seed: int = 0):
    from diffusers import SD3Transformer2DModel

    torch.manual_seed(seed)
    model = SD3Transformer2DModel(**TINY, **LAYOUTS[layout]).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    return model


def _native(state_dict: dict, prefix: str = "") -> MMDiTX:
    cfg = dict(sd3_unet_config(state_dict, prefix))
    assert cfg.pop("image_model") == "mmdit"
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        net = MMDiTX(**cfg).eval()
    net.load_state_dict({k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}, strict=True)
    return net


def _inputs(seed: int = 1, h: int = 6, w: int = 10):
    torch.manual_seed(seed)
    return torch.randn(2, 4, h, w), torch.tensor([700.0, 250.0]), torch.randn(2, 7, 24), torch.randn(2, 12)


# region the network against Diffusers


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_mmditx_matches_the_diffusers_transformer(layout):
    reference = _reference(layout)
    diffusers_sd = reference.state_dict()
    assert is_diffusers_sd3_transformer(diffusers_sd) and not is_sd3_state_dict(diffusers_sd)
    native_sd = convert_diffusers_sd3_transformer(diffusers_sd)
    assert is_sd3_state_dict(native_sd)
    net = _native(native_sd)

    cfg = sd3_unet_config(native_sd)
    assert cfg["depth"] == 2 and cfg["pos_embed_max_size"] == 8 and cfg["context_in_dim"] == 24 and cfg["adm_in_channels"] == 12
    assert cfg["qk_norm"] == (None if layout == "sd3-medium" else "rms")
    assert cfg["x_block_self_attn_layers"] == ((0,) if layout == "sd3.5-medium" else ())

    x, t, context, y = _inputs()
    with torch.no_grad():
        expected = reference(hidden_states=x, encoder_hidden_states=context, pooled_projections=y, timestep=t).sample
        got = net(x, t, context=context, y=y)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)


def test_odd_latent_sizes_are_padded_and_cropped_back():
    native_sd = convert_diffusers_sd3_transformer(_reference("sd3.5-medium").state_dict())
    net = _native(native_sd)
    x, t, context, y = _inputs(h=5, w=7)
    with torch.no_grad():
        out = net(x, t, context=context, y=y)
    assert out.shape == x.shape and torch.isfinite(out).all()


def test_a_latent_beyond_the_positional_grid_is_refused():
    net = _native(convert_diffusers_sd3_transformer(_reference("sd3-medium").state_dict()))
    x, t, context, y = _inputs(h=18, w=4)
    with pytest.raises(ValueError, match="positional grid"):
        net(x, t, context=context, y=y)


@pytest.mark.parametrize("layers", [[0], [1], [0, 1]])
def test_a_skipped_double_block_matches_diffusers_skip_layers(layers):
    from backend.patcher.base import set_model_options_patch_replace

    reference = _reference("sd3.5-medium")
    net = _native(convert_diffusers_sd3_transformer(reference.state_dict()))
    options = {"transformer_options": {}}
    for layer in layers:
        options = set_model_options_patch_replace(options, lambda args, extra: args, "dit", "double_block", layer)
    x, t, context, y = _inputs()
    with torch.no_grad():
        expected = reference(hidden_states=x, encoder_hidden_states=context, pooled_projections=y, timestep=t, skip_layers=layers).sample
        full = net(x, t, context=context, y=y)
        got = net(x, t, context=context, y=y, transformer_options=options["transformer_options"])
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
    assert not torch.allclose(got, full)


# endregion


# region detection


def _native_checkpoint(layout: str, prefix: str = "model.diffusion_model.") -> dict:
    return {prefix + k: v for k, v in convert_diffusers_sd3_transformer(_reference(layout).state_dict()).items()}


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_the_guess_is_sd3_for_every_layout(layout):
    import huggingface_guess
    from huggingface_guess import model_list

    sd = _native_checkpoint(layout)
    guess = huggingface_guess.guess(sd)
    assert type(guess) is model_list.SD3
    assert guess.huggingface_repo == "stabilityai/stable-diffusion-3.5-large" and guess.unet_target == "transformer"
    assert guess.sampling_settings["shift"] == 3.0
    assert detect_sd3_variant(guess.unet_config) == ("sd3.5-large" if layout == "sd3.5-large" else layout)


def test_large_turbo_is_told_by_its_modelspec_or_its_name():
    cfg = sd3_unet_config(_native_checkpoint("sd3.5-large"), "model.diffusion_model.")
    assert detect_sd3_variant(cfg, metadata={"modelspec.architecture": "stable-diffusion-v3.5-large-turbo"}) == "sd3.5-large-turbo"
    assert detect_sd3_variant(cfg, metadata={"modelspec.architecture": "stable-diffusion-v3.5-large"}) == "sd3.5-large"
    assert detect_sd3_variant(cfg, path="/m/sd3.5_large_turbo-Q8_0.gguf") == "sd3.5-large-turbo"
    assert detect_sd3_variant(cfg, path="/hub/models--x/snapshots/abc/transformer") == "sd3.5-large"
    assert detect_sd3_variant(cfg, path="/m/stable-diffusion-3.5-large-turbo/transformer") == "sd3.5-large-turbo"
    # the network decides Medium and SD3 Medium whatever the name says
    assert detect_sd3_variant(sd3_unet_config(_native_checkpoint("sd3.5-medium"), "model.diffusion_model."), path="turbo.safetensors") == "sd3.5-medium"


def test_real_key_layout_sizes():
    """The real releases' sizes (from their headers), as zero-sized meta tensors."""

    def ckpt(depth, qk, attn2, pos):
        hidden = 64 * depth
        sd = {
            "x_embedder.proj.weight": torch.empty(hidden, 16, 2, 2, device="meta"),
            "y_embedder.mlp.0.weight": torch.empty(hidden, 2048, device="meta"),
            "context_embedder.weight": torch.empty(hidden, 4096, device="meta"),
            "final_layer.linear.weight": torch.empty(64, hidden, device="meta"),
            "pos_embed": torch.empty(1, pos * pos, hidden, device="meta"),
        }
        for i in range(depth):
            sd[f"joint_blocks.{i}.context_block.attn.qkv.weight"] = torch.empty(3 * hidden, hidden, device="meta")
            if qk:
                sd[f"joint_blocks.{i}.context_block.attn.ln_q.weight"] = torch.empty(64, device="meta")
            if i in attn2:
                sd[f"joint_blocks.{i}.x_block.attn2.qkv.weight"] = torch.empty(3 * hidden, hidden, device="meta")
        return {f"model.diffusion_model.{k}": v for k, v in sd.items()}

    for name, args in {"sd3-medium": (24, False, (), 192), "sd3.5-medium": (24, True, tuple(range(13)), 384), "sd3.5-large": (38, True, (), 192)}.items():
        cfg = sd3_unet_config(ckpt(*args), "model.diffusion_model.")
        assert cfg["depth"] == args[0] and cfg["out_channels"] == 16 and cfg["num_patches"] == args[3] ** 2 and cfg["pos_embed_max_size"] == args[3]
        assert cfg["x_block_self_attn_layers"] == args[2]
        assert detect_sd3_variant(cfg) == name


def test_other_families_are_not_taken_for_sd3():
    from huggingface_guess import detection

    flux_like = {"model.diffusion_model.double_blocks.0.img_attn.qkv.weight": torch.empty(1), "model.diffusion_model.x_embedder.proj.weight": torch.empty(1)}
    assert not is_sd3_state_dict(flux_like)
    assert (detection.detect_unet_config(flux_like, "model.diffusion_model.") or {}).get("image_model") != "mmdit"
    # FIBO v1's Diffusers transformer shares SD3's attention names, not its patch embedding
    fibo_like = {"pos_embed.proj.weight": torch.empty(1), "transformer_blocks.0.attn.add_q_proj.weight": torch.empty(1), "context_embedder.weight": torch.empty(1), "x_embedder.weight": torch.empty(1)}
    assert not is_diffusers_sd3_transformer(fibo_like)
    flux_diffusers = {"x_embedder.weight": torch.empty(1), "transformer_blocks.0.attn.add_q_proj.weight": torch.empty(1), "context_embedder.weight": torch.empty(1), "single_transformer_blocks.0.proj_mlp.weight": torch.empty(1)}
    assert not is_diffusers_sd3_transformer(flux_diffusers)


def test_clip_target_follows_the_keys():
    from huggingface_guess import model_list

    guess = model_list.SD3({"image_model": "mmdit"})
    keys = {"text_encoders.clip_l.transformer.text_model.final_layer_norm.weight": 0, "text_encoders.clip_g.transformer.text_model.final_layer_norm.weight": 0}
    assert guess.clip_target(keys) == {"clip_l": "text_encoder", "clip_g": "text_encoder_2"}
    keys["text_encoders.t5xxl.transformer.encoder.final_layer_norm.weight"] = 0
    assert guess.clip_target(keys)["t5xxl"] == "text_encoder_3"
    assert "text_encoder_3" in guess.optional_components


# endregion


# region Diffusers files and folders


def test_a_diffusers_transformer_file_converts_through_convert_diffusers_mmdit():
    from backend.nn.model_capabilities import ensure_ext_capabilities_loaded
    from modules_forge.packages.comfy.utils import convert_diffusers_mmdit

    ensure_ext_capabilities_loaded()
    reference = _reference("sd3.5-medium")
    out = convert_diffusers_mmdit(reference.state_dict(), "")
    assert out is not None and is_sd3_state_dict(out)
    expected = convert_diffusers_sd3_transformer(reference.state_dict())
    assert out.keys() == expected.keys()
    for k in expected:
        torch.testing.assert_close(out[k], expected[k])


def test_a_diffusers_folder_loads_every_component(tmp_path):
    reference = _reference("sd3.5-medium")
    root = tmp_path / "stable-diffusion-3.5-medium"
    (root / "transformer").mkdir(parents=True)
    safetensors.torch.save_file({k: v.contiguous() for k, v in reference.state_dict().items()}, str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    (root / "transformer" / "config.json").write_text(json.dumps({"_class_name": "SD3Transformer2DModel"}))
    for name, key in (("text_encoder", "text_model.final_layer_norm.weight"), ("text_encoder_2", "text_model.final_layer_norm.weight"), ("text_encoder_3", "encoder.final_layer_norm.weight")):
        (root / name).mkdir()
        safetensors.torch.save_file({key: torch.ones(4)}, str(root / name / "model.safetensors"))
    (root / "vae").mkdir()
    safetensors.torch.save_file({"decoder.conv_in.weight": torch.ones(8, 16, 3, 3)}, str(root / "vae" / "diffusion_pytorch_model.safetensors"))
    (root / "model_index.json").write_text(json.dumps({"_class_name": "StableDiffusion3Pipeline", "_name_or_path": "stabilityai/stable-diffusion-3.5-medium", "transformer": ["diffusers", "SD3Transformer2DModel"]}))

    assert is_sd3_diffusers_dir(root)
    sd, metadata = load_sd3_diffusers_dir(root)
    assert is_sd3_state_dict(sd) and "model.diffusion_model.joint_blocks.0.x_block.attn2.qkv.weight" in sd
    assert "text_encoders.clip_l.transformer.text_model.final_layer_norm.weight" in sd
    assert "text_encoders.clip_g.transformer.text_model.final_layer_norm.weight" in sd
    assert "text_encoders.t5xxl.transformer.encoder.final_layer_norm.weight" in sd
    assert "first_stage_model.decoder.conv_in.weight" in sd
    assert metadata["sd3_name_or_path"] == "stabilityai/stable-diffusion-3.5-medium"

    from backend.nn.dit_registry import is_diffusers_checkpoint_dir

    assert is_diffusers_checkpoint_dir(root)
    assert not is_sd3_diffusers_dir(tmp_path)


# endregion


# region LoRA


def test_lora_names_land_on_the_fused_qkv_slices():
    reference = _reference("sd3.5-medium")
    native = {f"diffusion_model.{k}": v for k, v in convert_diffusers_sd3_transformer(reference.state_dict()).items()}
    key_map = sd3_lora_key_map(native, depth=2)
    hidden = 128
    for prefix in ("transformer.", "base_model.model."):
        assert key_map[f"{prefix}transformer_blocks.0.attn.to_k"] == ("diffusion_model.joint_blocks.0.x_block.attn.qkv.weight", (0, hidden, hidden))
        assert key_map[f"{prefix}transformer_blocks.0.attn.add_v_proj"] == ("diffusion_model.joint_blocks.0.context_block.attn.qkv.weight", (0, 2 * hidden, hidden))
        assert key_map[f"{prefix}transformer_blocks.0.attn2.to_q"] == ("diffusion_model.joint_blocks.0.x_block.attn2.qkv.weight", (0, 0, hidden))
        assert key_map[f"{prefix}transformer_blocks.1.ff.net.0.proj"] == "diffusion_model.joint_blocks.1.x_block.mlp.fc1.weight"
    assert key_map["lora_transformer_transformer_blocks_0_attn_to_out_0"] == "diffusion_model.joint_blocks.0.x_block.attn.proj.weight"
    assert key_map["lycoris_transformer_blocks_0_ff_context_net_2"] == "diffusion_model.joint_blocks.0.context_block.mlp.fc2.weight"
    # the scale/shift swap the conversion applies is applied to a LoRA's delta too
    target = key_map["transformer.norm_out.linear"]
    assert target[0] == "diffusion_model.final_layer.adaLN_modulation.1.weight" and target[1] is None and callable(target[2])
    # every target exists; the last block's absent context output projection is not mapped
    for target in key_map.values():
        assert (target if isinstance(target, str) else target[0]) in native
    assert "transformer.transformer_blocks.1.attn.to_add_out" not in key_map


def test_a_diffusers_lora_patches_the_same_weights_as_the_merged_reference():
    """A rank-2 LoRA on to_q / add_k_proj / ff merged into the Diffusers model equals the native
    model with the same LoRA applied through ``comfy.lora`` (offsets into the fused qkv)."""
    from modules_forge.packages.comfy import lora as comfy_lora

    reference = _reference("sd3.5-large")
    native = {f"diffusion_model.{k}": v.clone() for k, v in convert_diffusers_sd3_transformer(reference.state_dict()).items()}
    key_map = sd3_lora_key_map(native, depth=2)
    torch.manual_seed(3)
    lora = {}
    for name in ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.add_k_proj", "transformer_blocks.1.ff.net.2"):
        out_f, in_f = reference.get_submodule(name).weight.shape
        lora[f"transformer.{name}.lora_A.weight"] = torch.randn(2, in_f) * 0.1
        lora[f"transformer.{name}.lora_B.weight"] = torch.randn(out_f, 2) * 0.1
    patches, _ = comfy_lora.load_lora(lora, key_map)
    assert len(patches) == 3

    from backend.patcher.lora import merge_lora_to_weight

    merged = dict(native)
    for key, patch in patches.items():
        name, offset, fn = (key, None, None) if isinstance(key, str) else (key[0], key[1], key[2] if len(key) > 2 else None)
        merged[name] = merge_lora_to_weight([(1.0, patch, 1.0, offset, fn)], merged[name].clone(), key=name)

    with torch.no_grad():
        for name in ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.add_k_proj", "transformer_blocks.1.ff.net.2"):
            mod = reference.get_submodule(name)
            mod.weight += lora[f"transformer.{name}.lora_B.weight"] @ lora[f"transformer.{name}.lora_A.weight"]
    expected = convert_diffusers_sd3_transformer(reference.state_dict())
    for k, v in expected.items():
        torch.testing.assert_close(merged[f"diffusion_model.{k}"], v, rtol=1e-5, atol=1e-5)


# endregion


# region text conditioning


class _FakeClip:
    def __init__(self, width, tokens, pooled_width):
        self.width, self.tokens, self.pooled_width = width, tokens, pooled_width

    def __call__(self, prompt):
        n = len(prompt)
        return torch.full((n, self.tokens, self.width), float(self.width)), torch.full((n, self.pooled_width), float(self.pooled_width))


class _FakeT5:
    def __call__(self, prompt):
        return [torch.full((256, 4096), 5.0) for _ in prompt]


def _engine(with_t5: bool):
    from backend.diffusion_engine import sd35

    engine = object.__new__(sd35.StableDiffusion3)
    engine.forge_objects = type("F", (), {"clip": type("C", (), {"patcher": None})()})()
    engine.text_processing_engine_l = _FakeClip(768, 77, 768)
    engine.text_processing_engine_g = _FakeClip(1280, 77, 1280)
    engine.text_processing_engine_t5 = _FakeT5() if with_t5 else None
    return engine


@pytest.mark.parametrize("with_t5", [True, False])
def test_the_context_is_clip_lg_padded_to_4096_then_t5(monkeypatch, with_t5):
    from backend import memory_management

    monkeypatch.setattr(memory_management, "load_model_gpu", lambda *a, **k: None)
    cond = _engine(with_t5).get_learned_conditioning(["a cat", "a dog"])
    context, vector = cond["crossattn"], cond["vector"]
    assert vector.shape == (2, 2048)
    assert (vector[:, :768] == 768).all() and (vector[:, 768:] == 1280).all()
    # without a T5 its 256 tokens are zeros, not dropped: SD3 was trained with a dropped encoder's
    # output set to zero (Esser et al. 2024, B.3), and Diffusers fills them so (the CLIP context
    # alone, as ComfyUI does, gave darker, different SD3 Medium images than Diffusers on the same latents)
    assert context.shape == (2, 77 + 256, 4096)
    assert (context[:, :77, :768] == 768).all() and (context[:, :77, 768:2048] == 1280).all() and (context[:, :77, 2048:] == 0).all()
    assert (context[:, 77:] == (5 if with_t5 else 0)).all()


def test_the_clip_encoders_read_the_penultimate_layer_like_diffusers():
    import inspect

    from backend.diffusion_engine import sd35

    src = inspect.getsource(sd35.StableDiffusion3.__init__)
    assert src.count(" clip_skip=2,") == 2 and src.count("final_layer_norm=False") == 2
    assert "sd3_enable_t5" not in inspect.getsource(sd35)  # upstream's opt-in T5 (zeros by default) is gone


# endregion


# region Skip Layer Guidance


def test_slg_adds_cond_minus_skipped_cond_inside_its_window(monkeypatch):
    from backend.sampling import sampling_function

    seen = {}

    def fake_batch(model, cond, uncond, x, sigma, model_options):
        seen["replace"] = sorted(model_options["transformer_options"]["patches_replace"]["dit"])
        seen["uncond"] = uncond
        return torch.full_like(x, 0.25), None

    monkeypatch.setattr(sampling_function, "calc_cond_uncond_batch", fake_batch)
    post_cfg = sd3_slg_post_cfg([7, 8, 9], 2.5, sigma_start=0.99, sigma_end=0.9)
    x = torch.zeros(1, 4, 2, 2)
    args = {"denoised": torch.full_like(x, 1.0), "cond_denoised": torch.full_like(x, 0.75), "cond": [{}], "uncond": [{}], "model": None, "model_options": {}, "input": x}

    inside = post_cfg({**args, "sigma": torch.tensor([0.95])})
    torch.testing.assert_close(inside, torch.full_like(x, 1.0 + (0.75 - 0.25) * 2.5))
    assert seen["replace"] == [("double_block", 7), ("double_block", 8), ("double_block", 9)] and seen["uncond"] is None
    assert args["model_options"] == {}  # the sampler's options are not changed

    seen.clear()
    for sigma in (1.0, 0.9, 0.5):  # outside (the start step itself and the end are excluded, as in Stability's reference)
        assert post_cfg({**args, "sigma": torch.tensor([sigma])}) is args["denoised"]
    assert not seen
    assert post_cfg({**args, "sigma": torch.tensor([0.95]), "uncond": None}) is args["denoised"]


def test_the_slg_script_applies_to_sd35_medium_only(monkeypatch):
    from types import SimpleNamespace

    from backend.args import dynamic_args
    from modules.processing_scripts import slg

    class Unet:
        def __init__(self):
            self.model = SimpleNamespace(predictor=SimpleNamespace(percent_to_sigma=lambda p: 1.0 - p), diffusion_model=SimpleNamespace(joint_blocks=[0] * 24))
            self.post = []

        def clone(self):
            return self

        def set_model_sampler_post_cfg_function(self, fn):
            self.post.append(fn)

    monkeypatch.setattr(dynamic_args, "sd3", True)
    opts = SimpleNamespace(sd3_slg_enable=True, sd3_slg_layers="7, 8, 9, 40", sd3_slg_scale=2.5, sd3_slg_start_percent=0.01, sd3_slg_end_percent=0.2)
    monkeypatch.setattr(slg, "opts", opts)

    def run(variant, cfg):
        unet = Unet()
        p = SimpleNamespace(sd_model=SimpleNamespace(sd3_variant=variant, forge_objects=SimpleNamespace(unet=unet)), cfg_scale=cfg, extra_generation_params={})
        slg.SkipLayerGuidance.apply_sd3(p)
        return unet, p

    unet, p = run("sd3.5-medium", 4.0)
    assert len(unet.post) == 1 and p.extra_generation_params["SD3 SLG Layers"] == "7, 8, 9"
    assert p.extra_generation_params["SD3 SLG Scale"] == 2.5
    for variant, cfg in (("sd3.5-large", 4.0), ("sd3.5-large-turbo", 4.0), ("sd3-medium", 7.0), ("sd3.5-medium", 1.0)):
        unet, p = run(variant, cfg)
        assert not unet.post and not p.extra_generation_params
    opts.sd3_slg_enable = False
    unet, _ = run("sd3.5-medium", 4.0)
    assert not unet.post


# endregion


# region advice and presets


def test_presets_and_advice_follow_the_model_cards():
    from types import SimpleNamespace

    from backend.nn.dit_capabilities_ext import _sd3_structured_advice
    from backend.nn.sd3 import sd3_workflow_advice
    from modules_forge import presets

    assert presets.PresetArch.sd3.name == "sd3"
    assert (presets.STEPS[presets.PresetArch.sd3], presets.CFG[presets.PresetArch.sd3], presets.SHIFT[presets.PresetArch.sd3]) == (28, 3.5, 3.0)

    def p(variant, steps, cfg):
        return SimpleNamespace(sd_model=SimpleNamespace(is_sd3_engine=True, sd3_variant=variant), steps=steps, cfg_scale=cfg)

    assert sd3_workflow_advice(p("sd3.5-large-turbo", 4, 1.0)) == []
    turbo = _sd3_structured_advice(p("sd3.5-large-turbo", 28, 3.5))
    assert len(turbo) == 1 and turbo[0].patch == {"sampler.steps": {"value": 4}, "cfg_scale": {"value": 1.0}}
    medium = _sd3_structured_advice(p("sd3.5-medium", 4, 1.0))
    assert len(medium) == 1 and medium[0].patch == {"sampler.steps": {"value": 40}, "cfg_scale": {"value": 4.5}}
    assert sd3_workflow_advice(p("sd3.5-large", 28, 3.5)) == []
    assert sd3_workflow_advice(SimpleNamespace(sd_model=SimpleNamespace(), steps=4, cfg_scale=1.0)) == []


def test_an_api_request_without_a_shift_runs_at_the_documented_shift(tmp_path):
    """``/sdapi/v1`` requests carry ``distilled_cfg_scale`` = 3.5 (Flux's distilled CFG) when the
    caller leaves it out, and a shift-sampled engine read it as its Shift: SD 3 / 3.5 ran at 3.5,
    not the model cards' 3. The fields the request leaves out (after its infotext is pasted) take
    the loaded engine's ``default_shift``; a given or pasted one is kept, other engines unchanged."""
    from types import SimpleNamespace

    from remi.core.presets import apply_engine_default_shift, unset_shift_fields
    from remi.server.testing import server_app
    from remi.testing import webui_state

    with webui_state(), server_app(tmp_path):
        from modules import scripts
        from modules.api import api, models

        request = models.StableDiffusionTxt2ImgProcessingAPI(prompt="a fox")
        assert request.distilled_cfg_scale == 3.5 and unset_shift_fields(request) == ("distilled_cfg_scale", "hr_distilled_cfg")
        assert unset_shift_fields(models.StableDiffusionTxt2ImgProcessingAPI(distilled_cfg_scale=5.0)) == ("hr_distilled_cfg",)
        assert unset_shift_fields(models.StableDiffusionImg2ImgProcessingAPI()) == ("distilled_cfg_scale",)
        pasted = models.StableDiffusionTxt2ImgProcessingAPI(infotext="a fox\nSteps: 9, Sampler: Euler, Seed: 1, Shift: 4.5")
        api.Api.apply_infotext(None, pasted, "txt2img", script_runner=scripts.scripts_txt2img, mentioned_script_args={})
        assert pasted.distilled_cfg_scale == 4.5 and "distilled_cfg_scale" not in unset_shift_fields(pasted)

    def run(model, fields, value=3.5):
        p = SimpleNamespace(sd_model=model, distilled_cfg_scale=value, hr_distilled_cfg=value, default_shift_fields=fields)
        apply_engine_default_shift(p)
        return p.distilled_cfg_scale, p.hr_distilled_cfg

    sd3 = SimpleNamespace(use_shift=True, default_shift=3.0)
    assert run(sd3, unset_shift_fields(request)) == (3.0, 3.0)
    assert run(sd3, ("hr_distilled_cfg",), 5.0) == (5.0, 3.0)  # the given Shift is kept
    assert run(sd3, ()) == (3.5, 3.5)  # the UI's form always gives it
    assert run(SimpleNamespace(use_shift=False), unset_shift_fields(request)) == (3.5, 3.5)  # Flux: a distilled CFG
    assert run(SimpleNamespace(use_shift=True), unset_shift_fields(request)) == (3.5, 3.5)  # no documented default

    # the hooks: the API names the unset fields, processing applies them once the model is loaded
    api_src = (REPO / "modules/api/api.py").read_text(encoding="utf-8")
    assert api_src.count("p.default_shift_fields = unset_shift_fields(req)") == 1
    assert api_src.count("_run_generation_api(") >= 3  # definition + text2imgapi + img2imgapi
    processing_src = (REPO / "modules/processing.py").read_text(encoding="utf-8")
    after_load = processing_src.index("manage_model_and_prompt_cache(p)\n", processing_src.index("def process_images("))
    assert processing_src.index("apply_engine_default_shift(p)", after_load) < processing_src.index("res = process_images_inner(p)")
    assert "self.default_shift = SD3_SHIFT" in (REPO / "backend/diffusion_engine/sd35.py").read_text(encoding="utf-8")


def test_network_metadata_tells_sd3_from_sdxl_and_sd15():
    from remi import network_metadata as nm

    assert nm.detect_arch({"modelspec.architecture": "stable-diffusion-v3.5-medium/lora"}) == "sd3"
    assert nm.detect_arch({"modelspec.architecture": "stable-diffusion-v3-medium"}) == "sd3"
    assert nm.detect_arch({"ss_base_model_version": "sd3"}) == "sd3"
    assert nm.detect_arch({"ss_base_model_version": "sdxl_base_v1-0"}) == "xl"
    assert nm.detect_arch({"ss_base_model_version": "sd_v1"}) == "sd"


# endregion


# region upstream hooks (upstream removed SD3 in 850b242e8; each one-line hook is pinned)


def test_the_upstream_hooks_are_in_place():
    from huggingface_guess import latent, model_list

    from backend import loader
    from backend.diffusion_engine.sd35 import StableDiffusion3

    assert StableDiffusion3 in loader.possible_models
    assert model_list.SD3 in model_list.models
    assert latent.SD3().taesd_decoder_name == "taesd3_decoder"
    assert loader._DIT_SPECS["SD3Transformer2DModel"] == ("backend.nn.mmditx", "MMDiTX")
    src = pathlib.Path(loader.__file__).read_text(encoding="utf-8")
    for needle in ('"SD3Transformer2DModel"', 'model_type = "sd3"', "detect_sd3_variant", "optional_components", "dynamic_args.sd3 ="):
        assert needle in src, needle
    lora_src = (REPO / "modules_forge" / "packages" / "comfy" / "lora.py").read_text(encoding="utf-8")
    assert "lora_key_map_for_model" in lora_src
    from backend.nn.dit_registry import get_dit_capability

    assert get_dit_capability("sd3").lora_key_map is not None
    slg_src = (REPO / "modules" / "processing_scripts" / "slg.py").read_text(encoding="utf-8")
    assert "apply_sd3" in slg_src


def _replace(asd, sd=None):
    from huggingface_guess import model_list

    from backend.loader import replace_state_dict

    sd = {"model.diffusion_model.joint_blocks.0.context_block.attn.qkv.weight": torch.zeros(1)} if sd is None else sd
    return replace_state_dict(sd, asd, {}, model_list.SD3({"image_model": "mmdit"}), "x.safetensors")


def test_separate_text_encoders_land_under_text_encoders():
    clip_g = {"text_model.encoder.layers.0.layer_norm1.bias": torch.zeros(1280), "text_model.encoder.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2), "text_projection.weight": torch.zeros(2, 2)}
    sd = _replace(clip_g)
    assert "text_encoders.clip_g.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight" in sd  # not converted to OpenCLIP's resblocks
    assert "text_encoders.clip_g.transformer.text_projection.weight" in sd

    sd = _replace({"text_model.encoder.layers.0.layer_norm1.bias": torch.zeros(768), "text_model.final_layer_norm.weight": torch.zeros(768)})
    assert "text_encoders.clip_l.transformer.text_model.final_layer_norm.weight" in sd

    sd = _replace({"encoder.block.0.layer.0.SelfAttention.k.weight": torch.zeros(1), "shared.weight": torch.zeros(32128, 1)})
    assert "text_encoders.t5xxl.transformer.encoder.block.0.layer.0.SelfAttention.k.weight" in sd

    sd = _replace({"decoder.conv_in.weight": torch.zeros(512, 16, 3, 3)})
    assert "first_stage_model.decoder.conv_in.weight" in sd


def test_ai_toolkit_dotted_text_encoder_lora_names():
    """ai-toolkit saves SD3 text-encoder LoRAs as ``lora_te1.text_model...`` / ``lora_te2.text_model...``
    (e.g. AlekseyCalvin/Mayakovsky_Posters_SD3.5-M_rank16)."""
    from types import SimpleNamespace

    from modules_forge.packages.comfy.lora import model_lora_keys_clip

    keys = {f"{enc}.transformer.text_model.encoder.layers.0.{part}.weight": None for enc in ("clip_l", "clip_g") for part in ("mlp.fc1", "self_attn.q_proj")}
    key_map = model_lora_keys_clip(SimpleNamespace(state_dict=lambda: keys))
    assert key_map["lora_te1.text_model.encoder.layers.0.mlp.fc1"] == "clip_l.transformer.text_model.encoder.layers.0.mlp.fc1.weight"
    assert key_map["lora_te2.text_model.encoder.layers.0.self_attn.q_proj"] == "clip_g.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight"
    assert key_map["lora_te2_text_model_encoder_layers_0_mlp_fc1"] == "clip_g.transformer.text_model.encoder.layers.0.mlp.fc1.weight"


def _scaled_fp8_layer(sd: dict, stem: str) -> None:
    sd[f"{stem}.weight"] = torch.randn(4, 4).to(torch.float8_e4m3fn)
    sd[f"{stem}.scale_weight"] = torch.tensor(0.5)


def test_every_scaled_fp8_component_of_a_checkpoint_is_converted():
    """Comfy's ``sd3.5_large_fp8_scaled`` scales both the DiT and the bundled T5, with one
    ``scaled_fp8`` marker each; converting only the first marker's component left the T5 unscaled
    (its ``scale_weight``s were reported as unexpected keys and dropped)."""
    from backend.state_dict import convert_quantization, detect_quantization

    dit, t5 = "model.diffusion_model.joint_blocks.0.x_block.attn.qkv", "text_encoders.t5xxl.transformer.encoder.block.0.layer.0.SelfAttention.q"
    sd = {"model.diffusion_model.scaled_fp8": torch.empty(0, dtype=torch.float8_e4m3fn), "text_encoders.t5xxl.transformer.scaled_fp8": torch.empty(0, dtype=torch.float8_e4m3fn)}
    _scaled_fp8_layer(sd, dit)
    _scaled_fp8_layer(sd, t5)
    sd["text_encoders.clip_l.transformer.text_model.final_layer_norm.weight"] = torch.ones(4)

    out, _ = convert_quantization(sd, {})

    assert not [k for k in out if k.endswith(("scaled_fp8", ".scale_weight"))]
    for stem in (dit, t5):
        assert out[f"{stem}.weight_scale"].item() == 0.5
        assert json.loads(out[f"{stem}.comfy_quant"].numpy().tobytes()) == {"format": "float8_e4m3fn"}
    assert "text_encoders.clip_l.transformer.text_model.final_layer_norm.weight" in out
    t5_sd = {k[len("text_encoders.t5xxl.transformer.") :]: v for k, v in out.items() if k.startswith("text_encoders.t5xxl.transformer.")}
    assert detect_quantization(t5_sd) == {"mixed_ops": True, "TE": True, "layout": "TensorCoreFP8E4M3Layout"}

    # a root marker (a stand-alone scaled file) next to an inner one: the inner keeps its own settings
    sd = {"scaled_fp8": torch.empty(0, dtype=torch.float8_e4m3fn), "inner.scaled_fp8": torch.empty(2, dtype=torch.float8_e4m3fn)}
    _scaled_fp8_layer(sd, "a")
    _scaled_fp8_layer(sd, "inner.b")
    out, _ = convert_quantization(sd, {})
    assert json.loads(out["a.comfy_quant"].numpy().tobytes()) == {"format": "float8_e4m3fn"}
    assert json.loads(out["inner.b.comfy_quant"].numpy().tobytes()) == {"format": "float8_e4m3fn", "full_precision_matrix_mult": True}
    assert not [k for k in out if k.endswith(("scaled_fp8", ".scale_weight"))]


# endregion
