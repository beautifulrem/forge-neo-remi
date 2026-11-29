"""Bria FIBO (v1, Remi): the DiT (diffusers ``BriaFiboTransformer2DModel``), SmolLM3-3B and the
Wan 2.2 VAE, each against its diffusers / transformers reference; detection and loading of single
files and of a Diffusers folder; the text engine's hidden states; the dynamic time shift."""

from __future__ import annotations

import json
import os

import pytest
import safetensors.torch
import torch

from backend import operations
from backend.nn.fibo1 import Fibo1Transformer, fibo1_unet_config, is_fibo1_state_dict, load_fibo1_diffusers_dir

TINY_DIT = {"patch_size": 1, "in_channels": 8, "num_layers": 2, "num_single_layers": 3, "attention_head_dim": 16, "num_attention_heads": 2, "joint_attention_dim": 24, "axes_dims_rope": [4, 6, 6], "text_encoder_dim": 12}
TINY_TE = {"vocab_size": 300, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 8, "num_attention_heads": 4, "num_key_value_heads": 2, "rope_theta": 5e6, "rms_norm_eps": 1e-6, "no_rope_layer_interval": 4}
TINY_VAE = {"base_dim": 32, "decoder_base_dim": 48, "z_dim": 8, "dim_mult": [1, 2, 4, 4], "num_res_blocks": 2, "attn_scales": [], "temperal_downsample": [False, True, True], "in_channels": 12, "out_channels": 12, "is_residual": True, "patch_size": 2, "scale_factor_spatial": 16, "scale_factor_temporal": 4}


def _reference_dit(seed: int = 0):
    from diffusers import BriaFiboTransformer2DModel

    torch.manual_seed(seed)
    model = BriaFiboTransformer2DModel(**TINY_DIT).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
    return model


def _native_dit(state_dict: dict) -> Fibo1Transformer:
    cfg = dict(fibo1_unet_config(state_dict))
    assert cfg.pop("image_model") == "fibo1"
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        return Fibo1Transformer(**cfg, axes_dims_rope=tuple(TINY_DIT["axes_dims_rope"])).eval()


def _reference_te(**overrides):
    from transformers import SmolLM3Config, SmolLM3Model

    torch.manual_seed(0)
    config = SmolLM3Config(**{**TINY_TE, **overrides}, pad_token_id=0, bos_token_id=1, eos_token_id=2, attn_implementation="eager")
    return SmolLM3Model(config).eval()


def _native_te(reference):
    from backend.nn.llm.llama import SmolLM3_3B

    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        model = SmolLM3_3B({**TINY_TE, "no_rope_layers": reference.config.no_rope_layers})
    result = model.load_state_dict({f"model.{k}": v for k, v in reference.state_dict().items()}, strict=False)
    assert not result.missing_keys and not result.unexpected_keys
    return model.eval()


def _reference_vae():
    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    return AutoencoderKLWan(**TINY_VAE, latents_mean=[0.0] * 8, latents_std=[1.0] * 8).eval()


# region the networks against their references


@pytest.mark.parametrize("states", [4, 7])  # fewer hidden states than blocks (the last repeats), or more (the last ones)
def test_dit_matches_the_diffusers_reference(states):
    reference = _reference_dit()
    sd = reference.state_dict()
    assert is_fibo1_state_dict(sd)
    net = _native_dit(sd)
    net.load_state_dict(sd, strict=True)

    B, C, H, W, L = 2, 8, 3, 5, 7
    torch.manual_seed(1)
    hidden = torch.randn(B, L, states, 12)
    x, sigma = torch.randn(B, C, H, W), torch.tensor([0.7, 0.3])
    blocks = TINY_DIT["num_layers"] + TINY_DIT["num_single_layers"]
    layers = [hidden[:, :, i] for i in range(states)]
    layers = layers[states - blocks :] if states >= blocks else layers + [layers[-1]] * (blocks - states)
    img_ids = torch.zeros(H, W, 3)
    img_ids[..., 1] += torch.arange(H)[:, None]
    img_ids[..., 2] += torch.arange(W)[None]
    with torch.no_grad():
        expected = reference(
            hidden_states=x.flatten(2).transpose(1, 2),
            encoder_hidden_states=torch.cat((hidden[:, :, -1], hidden[:, :, -2]), dim=-1),
            text_encoder_layers=layers,
            timestep=sigma * 1000,
            img_ids=img_ids.reshape(-1, 3),
            txt_ids=torch.zeros(L, 3),
            return_dict=False,
        )[0]
        out = net(x, sigma, hidden.flatten(2))
    torch.testing.assert_close(out, expected.transpose(1, 2).reshape(B, C, H, W), atol=2e-5, rtol=1e-5)


def test_smollm3_matches_transformers_with_its_layers_without_rope():
    reference = _reference_te()
    assert reference.config.no_rope_layers == [1, 1, 1, 0, 1, 1, 1, 0]
    model = _native_te(reference)
    ids = torch.randint(3, 300, (1, 23), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected = reference(ids, output_hidden_states=True).hidden_states
        _, states = model(ids, intermediate_output="all", final_layer_norm_intermediate=False, dtype=torch.float32)
    assert states.shape == (1, len(expected), 23, 64)
    for i, state in enumerate(expected):
        torch.testing.assert_close(states[:, i], state, atol=2e-5, rtol=1e-5)

    # every layer rotary: not SmolLM3 (the layers without RoPE matter)
    with torch.no_grad():
        model.model.rope_layers = None
        _, rotary = model(ids, intermediate_output="all", final_layer_norm_intermediate=False, dtype=torch.float32)
    assert not torch.allclose(rotary[:, -1], expected[-1], atol=1e-3)


def test_wan22_vae_converts_from_diffusers_exactly():
    from backend.nn.qwen21_diffusers import convert_diffusers_qwen21_vae, is_diffusers_qwen21_vae
    from backend.nn.qwen21_vae import Wan22VAE

    reference = _reference_vae()
    sd = reference.state_dict()
    assert is_diffusers_qwen21_vae(sd)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32):
        vae = Wan22VAE(dim=32, dec_dim=48, z_dim=8, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temporal_downsample=[False, True, True], image_channels=3, patch_size=2, temporal_kernel=3)
    result = vae.load_state_dict(convert_diffusers_qwen21_vae(sd), strict=False)
    assert not result.missing_keys and not result.unexpected_keys

    image = torch.rand(1, 3, 64, 96, generator=torch.Generator().manual_seed(3)) * 2 - 1
    with torch.no_grad():
        expected = reference.encode(image[:, :, None]).latent_dist.mode()[:, :, 0]
        latent = vae.encode(image)
        torch.testing.assert_close(latent, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vae.decode(expected), reference.decode(expected[:, :, None]).sample[:, :, 0], atol=1e-5, rtol=1e-5)


def test_latent_format_is_the_pipelines_normalization():
    from huggingface_guess import latent

    from backend.loader import HF

    with open(os.path.join(HF, "briaai", "FIBO", "vae", "config.json"), encoding="utf-8") as file:
        config = json.load(file)
    fmt = latent.Fibo1()
    torch.testing.assert_close(fmt.latents_mean.flatten(), torch.tensor(config["latents_mean"]))
    torch.testing.assert_close(fmt.latents_std.flatten(), torch.tensor(config["latents_std"]))
    z = torch.randn(1, 48, 4, 4)
    # the pipeline decodes ``z / (1 / std) + mean``
    torch.testing.assert_close(fmt.process_out(z), z * torch.tensor(config["latents_std"]).view(1, 48, 1, 1) + torch.tensor(config["latents_mean"]).view(1, 48, 1, 1))
    torch.testing.assert_close(fmt.process_in(fmt.process_out(z)), z, atol=1e-5, rtol=1e-5)


# endregion

# region detection & loading


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_single_files_route_to_fibo1_and_load_every_key(tmp_path, prefix):
    from huggingface_guess import model_list

    from backend.diffusion_engine.fibo1 import Fibo1 as Fibo1Engine
    from backend.loader import possible_models, split_state_dict
    from backend.nn.fibo2 import is_fibo2_state_dict

    sd = _reference_dit().state_dict()
    assert not is_fibo2_state_dict(sd)
    path = tmp_path / "fibo_bf16.safetensors"
    safetensors.torch.save_file({prefix + k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}, str(path))

    state_dicts, guess = split_state_dict(str(path))
    assert isinstance(guess, model_list.Fibo1) and guess.huggingface_repo == "briaai/FIBO"
    assert guess.unet_config["num_layers"] == 2 and guess.unet_config["num_single_layers"] == 3 and guess.unet_config["text_encoder_dim"] == 12
    assert guess.clip_target == {"smollm3_3b.transformer": "text_encoder"} and guess.model_type.name == "FLUX"
    assert Fibo1Engine in possible_models and model_list.Fibo1 in Fibo1Engine.matched_guesses

    transformer_sd = state_dicts["transformer"]
    result = _native_dit(transformer_sd).load_state_dict(transformer_sd, strict=False)
    assert not result.missing_keys and not result.unexpected_keys


def test_the_flux_converter_leaves_fibo1_alone():
    from modules_forge.packages.comfy.utils import convert_diffusers_mmdit

    sd = _reference_dit().state_dict()
    assert "x_embedder.weight" in sd and "transformer_blocks.0.attn.add_q_proj.weight" in sd  # Flux's block names
    out = convert_diffusers_mmdit(dict(sd), "")
    assert out is None or "double_blocks.0.img_attn.qkv.weight" not in out  # never renamed to a Flux checkpoint


def test_vae_patcher_takes_the_wan22_geometry():
    from backend.nn.qwen21_vae import Wan22VAE
    from backend.patcher.vae import VAE

    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32):
        model = Wan22VAE(dim=32, dec_dim=48, z_dim=8, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temporal_downsample=[False, True, True], image_channels=3, patch_size=2, temporal_kernel=3)
    vae = VAE(model=model, is_fibo1=True)
    assert (vae.downscale_ratio, vae.upscale_ratio, vae.latent_dim, vae.latent_channels) == (16, 16, 2, 8)


def test_fibo2_is_not_taken_for_fibo1():
    import importlib.util

    spec = importlib.util.spec_from_file_location("bria_fibo2_transformer_reference", os.path.join(os.path.dirname(__file__), "fixtures", "parity", "bria_fibo2_transformer_reference.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fibo2 = module.BriaFibo2Transformer2DModel(in_channels=32, dim=256, n_layers=3, n_refiner_layers=1, n_heads=2, cap_feat_dim=48, injection_layer_ids=(1,), perceiver_num_layers=1)
    assert not is_fibo1_state_dict(fibo2.state_dict())


def test_diffusers_folder_loads_with_its_components(tmp_path):
    from huggingface_guess import model_list

    from backend.loader import split_state_dict
    from backend.nn.dit_registry import is_diffusers_checkpoint_dir

    folder = tmp_path / "FIBO"
    for component in ("transformer", "text_encoder", "vae"):
        (folder / component).mkdir(parents=True)
    (folder / "model_index.json").write_text(json.dumps({"_class_name": "BriaFiboPipeline", "transformer": ["diffusers", "BriaFiboTransformer2DModel"]}), encoding="utf-8")
    (folder / "transformer" / "config.json").write_text(json.dumps({"_class_name": "Bria4Transformer2DModel"}), encoding="utf-8")
    safetensors.torch.save_file({k: v.contiguous() for k, v in _reference_dit().state_dict().items()}, str(folder / "transformer" / "diffusion_pytorch_model.safetensors"))
    te = _reference_te()
    safetensors.torch.save_file({f"model.{k}": v.contiguous() for k, v in te.state_dict().items()}, str(folder / "text_encoder" / "model.safetensors"))
    safetensors.torch.save_file({k: v.contiguous() for k, v in _reference_vae().state_dict().items()}, str(folder / "vae" / "diffusion_pytorch_model.safetensors"))
    assert is_diffusers_checkpoint_dir(folder)

    sd, metadata = load_fibo1_diffusers_dir(folder)
    assert metadata["license"] == "CC-BY-NC-4.0" and metadata["commercial_use"] == "false"
    assert "model.diffusion_model.caption_projection.0.linear.weight" in sd and "vae.encoder.conv1.weight" in sd
    assert "text_encoders.smollm3_3b.transformer.model.layers.0.self_attn.q_proj.weight" in sd

    state_dicts, guess = split_state_dict(str(folder))
    assert isinstance(guess, model_list.Fibo1)
    assert "model.layers.0.self_attn.q_proj.weight" in state_dicts["text_encoder"] and "decoder.head.2.weight" in state_dicts["vae"]
    result = _native_dit(state_dicts["transformer"]).load_state_dict(state_dicts["transformer"], strict=False)
    assert not result.missing_keys and not result.unexpected_keys


def test_loader_builds_the_text_encoder_and_vae_from_their_configs(tmp_path):
    from backend.loader import load_huggingface_component
    from backend.nn.qwen21_vae import Wan22VAE

    te = _reference_te()
    (tmp_path / "text_encoder").mkdir()
    (tmp_path / "text_encoder" / "config.json").write_text(json.dumps({**TINY_TE, "no_rope_layers": te.config.no_rope_layers, "model_type": "smollm3"}), encoding="utf-8")
    model = load_huggingface_component(None, "text_encoder", "transformers", "SmolLM3ForCausalLM", str(tmp_path), {f"model.{k}": v for k, v in te.state_dict().items()})
    assert type(model).__name__ == "SmolLM3_3B" and model.model.rope_layers == [1, 1, 1, 0, 1, 1, 1, 0]

    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    reference = AutoencoderKLWan(**{**TINY_VAE, "z_dim": 48}, latents_mean=[0.0] * 48, latents_std=[1.0] * 48).eval()
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae" / "config.json").write_text(json.dumps({"_class_name": "AutoencoderKLWan", **TINY_VAE, "z_dim": 48}), encoding="utf-8")
    vae = load_huggingface_component(None, "vae", "diffusers", "AutoencoderKLWan", str(tmp_path), reference.state_dict())  # diffusers keys, converted on load
    assert isinstance(vae, Wan22VAE) and vae.z_dim == 48 and vae.patch_size == 2
    image = torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(4)) * 2 - 1
    reference.to(next(vae.parameters()).dtype).float()  # as stored (the VAE dtype)
    with torch.no_grad():
        expected = reference.encode(image[:, :, None]).latent_dist.mode()[:, :, 0]
        torch.testing.assert_close(vae.float().encode(image), expected, atol=1e-5, rtol=1e-5)


def test_local_config_folder_has_every_component():
    from diffusers import DiffusionPipeline
    from transformers import PreTrainedTokenizerFast

    from backend.huggingface import ensure_tokenizer
    from backend.loader import HF
    from backend.text_processing.fibo1_engine import BOS

    root = os.path.join(HF, "briaai", "FIBO")
    index = DiffusionPipeline.load_config(root)
    assert index["transformer"] == ["diffusers", "BriaFiboTransformer2DModel"] and index["vae"] == ["diffusers", "AutoencoderKLWan"]
    assert index["text_encoder"] == ["transformers", "SmolLM3ForCausalLM"]
    with open(os.path.join(root, "transformer", "config.json"), encoding="utf-8") as file:
        config = json.load(file)
    assert (config["num_layers"], config["num_single_layers"], config["in_channels"]) == (8, 38, 48)
    with open(os.path.join(root, "text_encoder", "config.json"), encoding="utf-8") as file:
        te = json.load(file)
    assert te["no_rope_layers"] == [0 if (i + 1) % 4 == 0 else 1 for i in range(36)]
    tokenizer = PreTrainedTokenizerFast.from_pretrained(ensure_tokenizer(os.path.join(root, "tokenizer")))
    ids = tokenizer('{"short_description": "an owl"}', add_special_tokens=True)["input_ids"]
    assert BOS not in ids and len(ids) > 4  # no BOS: the prompt is encoded as written


# endregion

# region the text engine & sampling


def test_text_engine_keeps_every_hidden_state(monkeypatch):
    from backend import memory_management
    from backend.text_processing import fibo1_engine

    monkeypatch.setattr(memory_management, "text_encoder_device", lambda: torch.device("cpu"))
    reference = _reference_te()
    model = _native_te(reference)
    engine = fibo1_engine.Fibo1TextEngine.__new__(fibo1_engine.Fibo1TextEngine)
    engine.text_encoder = fibo1_engine.SDClipModel(model, layer="all", layer_idx=None, special_tokens={"pad": 0}, layer_norm_hidden_state=False)
    ids = {"": [fibo1_engine.BOS], '{"a": 1}': [5, 6, 7, 8]}
    engine.token_ids = lambda text: ids[text]

    monkeypatch.setattr(fibo1_engine, "BOS", 1)
    ids[""] = [1]
    cond, again, empty = engine(['{"a": 1}', '{"a": 1}', ""])
    assert again is cond and cond.dtype == torch.bfloat16 and cond.shape == (4, 9 * 64) and empty.shape == (1, 9 * 64)
    with torch.no_grad():
        expected = reference(torch.tensor([[5, 6, 7, 8]]), output_hidden_states=True).hidden_states
    # both sides are rounded to bf16: a float32 difference across CPUs (x86 vs ARM matmul order) can land one bf16 step apart
    torch.testing.assert_close(cond.float().view(4, 9, 64), torch.stack(expected, dim=2)[0].bfloat16().float(), rtol=2**-7, atol=1e-5)

    # the DiT reads the last two as its text stream
    dit = Fibo1Transformer(in_channels=4, num_layers=1, num_single_layers=1, attention_head_dim=8, num_attention_heads=2, joint_attention_dim=128, text_encoder_dim=64, axes_dims_rope=(2, 3, 3))
    prompt, layers = dit.text_layers(cond[None].float())
    torch.testing.assert_close(prompt[0], torch.cat((cond.float().view(4, 9, 64)[:, 8], cond.float().view(4, 9, 64)[:, 7]), dim=-1))
    assert len(layers) == 2 and torch.equal(layers[-1], layers[-2]) is False


def test_the_time_shift_follows_the_resolution():
    from backend.diffusion_engine.fibo1 import fibo1_shift

    assert fibo1_shift(1024, 1024) == pytest.approx(1.15)
    assert fibo1_shift(256, 256) == pytest.approx(0.5)
    assert fibo1_shift(1216, 832) == pytest.approx(0.5 + 0.65 * (76 * 52 - 256) / 3840)


def test_capability_is_registered_apart_from_fibo2():
    from backend.nn.dit_registry import get_dit_capability
    from remi.testing import extended_dit_capabilities

    with extended_dit_capabilities():
        cap = get_dit_capability("fibo1")
        assert cap is not None and cap.dit_cls_name == "BriaFiboTransformer2DModel"
        assert cap.matches_state_dict(_reference_dit().state_dict())
        assert not get_dit_capability("fibo").matches_state_dict(_reference_dit().state_dict())
        assert cap.block_linear_filter("transformer_blocks.0.attn.to_q.weight") and not cap.block_linear_filter("x_embedder.weight")


# endregion
