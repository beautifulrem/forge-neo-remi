"""Moss-Image and Moss-Image-Edit (upstream be6fa5d4 "Moss-Image", c6c2b43d
"Moss-Image-Edit") as Remi sees them without loading the 9B text encoder or
the DiT: detection and the loader's engine list, the converted
``moss_do_reference`` setting, the engine's reference routing and its prompt
token count (the SPA token counter calls ``get_prompt_lengths_on_ui``)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "backend" / "huggingface" / "OpenMOSS-Team" / "MOSS-Image-SFT"
IMAGE_PAD = 248056  # "<|image_pad|>", replaced by the reference images
PAD = 248044  # "<|endoftext|>"


def _dit_state_dict(dim=256, ffn=512, layers=3, prefix="model.diffusion_model."):
    sd = {f"{prefix}shared_block_modulation.weight": torch.empty(6 * dim, 4)}
    for index in range(layers):
        sd[f"{prefix}layers.{index}.proj.ffn_up_gate.weight"] = torch.empty(2 * ffn, 4)
        sd[f"{prefix}layers.{index}.proj.qkv.weight"] = torch.empty(3 * dim, 4)
    return sd


def test_a_moss_dit_is_detected_and_has_an_engine():
    from huggingface_guess import guess, model_list

    from backend.diffusion_engine.moss_image import MOSSImage
    from backend.loader import possible_models

    config = guess(_dit_state_dict())
    assert isinstance(config, model_list.MOSSImage) and config.huggingface_repo == "OpenMOSS-Team/MOSS-Image-SFT"
    assert config.unet_config == {"dim": 256, "ffn_dim": 512, "num_heads": 2, "num_layers": 3, "fused_qkv": True}
    assert MOSSImage in possible_models and model_list.MOSSImage in MOSSImage.matched_guesses
    # The diffusers layout the loader builds the components from ships with Remi.
    for component in ("model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json", "transformer/config.json", "vae/config.json", "tokenizer/tokenizer_config.json"):
        assert (REPO / component).is_file(), component


def test_the_reference_setting_offers_every_method_the_engine_knows():
    from backend.diffusion_engine.moss_image import REFERENCE_METHODS
    from modules import shared_options
    from remi import ui

    info = shared_options.options_templates["moss_do_reference"]
    args = info.component_args() if callable(info.component_args) else info.component_args
    assert info.component is ui.Choice and info.default == "Disable"
    assert tuple(args["choices"]) == ("Disable", *REFERENCE_METHODS)


class _TextEngine:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, images=()):
        self.calls.append((list(prompt), list(images)))
        return ["cond"]


@pytest.fixture
def engine(monkeypatch):
    from backend import memory_management
    from backend.args import dynamic_args
    from backend.diffusion_engine import moss_image

    monkeypatch.setattr(memory_management, "load_model_gpu", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", None)
    monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)
    model = moss_image.MOSSImage.__new__(moss_image.MOSSImage)
    model.forge_objects = SimpleNamespace(clip=SimpleNamespace(patcher=object()))
    model.text_processing_engine_qwen = _TextEngine()
    model.ref_latents = []
    model.ini_latent = None
    # (vision input, reference latent) per image, without the VAE
    model.encode_vision = lambda image: (("vision", image), ("latent", image))
    return model


def _prompt(*texts, negative=False):
    from modules.prompt_parser import SdConditioning

    return SdConditioning(list(texts), is_negative_prompt=negative)


@pytest.mark.parametrize(
    "mode,method,vision",
    [("ai-toolkit", "index_timestep_zero_isolated", True), ("Moss-Image-Edit", "index_timestep_zero_text_start", False)],
)
def test_reference_methods_route_the_img2img_image_and_stitched_references(engine, monkeypatch, mode, method, vision):
    from backend.args import dynamic_args
    from backend.diffusion_engine import moss_image

    monkeypatch.setattr(moss_image, "opts", SimpleNamespace(moss_do_reference=mode))
    engine.ini_latent, engine.ref_latents = "init", ["stitched"]

    engine.get_learned_conditioning(_prompt("make it blue"))
    ((prompt, images),) = engine.text_processing_engine_qwen.calls
    assert prompt == ["make it blue"] and images == ([("vision", "init"), ("vision", "stitched")] if vision else [])
    assert dynamic_args.moss_reference_method == method and dynamic_args.ref_latents == [("latent", "init"), ("latent", "stitched")]
    assert engine.ini_latent is None  # consumed by the positive prompt

    engine.get_learned_conditioning(_prompt("", negative=True))  # the negative prompt keeps them
    assert engine.text_processing_engine_qwen.calls[-1] == ([""], [])
    assert dynamic_args.moss_reference_method == method and len(dynamic_args.ref_latents) == 2


def test_disabled_references_clear_the_previous_ones(engine, monkeypatch):
    from backend.args import dynamic_args
    from backend.diffusion_engine import moss_image

    monkeypatch.setattr(moss_image, "opts", SimpleNamespace(moss_do_reference="Disable"))
    dynamic_args.ref_latents.append("stale")
    dynamic_args.moss_reference_method, dynamic_args.moss_ref_kv = "index_timestep_zero_isolated", "kv"
    engine.ref_latents = ["stitched"]

    engine.get_learned_conditioning(_prompt("a cat"))
    assert engine.text_processing_engine_qwen.calls == [(["a cat"], [])]
    assert dynamic_args.ref_latents == [] and dynamic_args.moss_reference_method is None and dynamic_args.moss_ref_kv is None


@pytest.fixture(scope="module")
def text_engine(tmp_path_factory):
    import shutil

    from transformers import Qwen2TokenizerFast

    from backend.huggingface import Token, compare_sha256, decompress, sha256
    from backend.text_processing.engines import Qwen359BEngine

    tokenizer_dir = REPO / "tokenizer"
    if not (tokenizer_dir / "tokenizer.json").is_file():
        # Not decompressed yet (the launcher does it): the shipped archive, in a
        # scratch folder rather than the checkout.
        scratch = tmp_path_factory.mktemp("moss-tokenizer")
        shutil.copy(tokenizer_dir / "tokenizer_config.json", scratch)
        decompress(Token.moss_compress, str(scratch / "tokenizer.json"))
        compare_sha256(str(scratch / "tokenizer.json"), sha256.moss)
        tokenizer_dir = scratch
    encoder = torch.nn.Module()
    encoder.num_layers = 32
    return Qwen359BEngine(text_encoder=encoder, tokenizer=Qwen2TokenizerFast.from_pretrained(str(tokenizer_dir)))


def test_prompt_lengths_count_the_chat_template(text_engine):
    from backend.diffusion_engine.moss_image import MOSSImage

    model = MOSSImage.__new__(MOSSImage)
    model.text_processing_engine_qwen = text_engine
    empty, _ = model.get_prompt_lengths_on_ui("")
    count, limit = model.get_prompt_lengths_on_ui("a red bicycle by the sea")
    assert empty > 0 and count > empty and limit == 999  # no 75-token chunks: one sequence
    long = " ".join(["cat"] * 1200)
    assert model.get_prompt_lengths_on_ui(long)[1] == model.get_prompt_lengths_on_ui(long)[0] > 999


def test_reference_images_fill_the_image_pad_tokens(text_engine):
    images = [torch.zeros(1, 8, 8, 3), torch.ones(1, 8, 8, 3)]
    (tokens,) = text_engine._tokenize_with_weights("swap the colours", images)
    filled = [token for token, *_ in tokens if isinstance(token, dict)]
    assert [item["data"] for item in filled] == images and all(item["type"] == "image" for item in filled)
    assert IMAGE_PAD not in [token for token, *_ in tokens]
    (plain,) = text_engine._tokenize_with_weights("swap the colours", [])
    assert not any(isinstance(token, dict) for token, *_ in plain) and PAD not in [token for token, *_ in plain]


def _tiny_moss_dit(*, fused_qkv: bool = False, num_layers: int = 2, dim: int = 32, ffn_dim: int = 64, num_heads: int = 2, text_dim: int = 16, latent_channels: int = 8):
    from backend.nn.moss_image import MOSSImage as MOSSDiT
    from backend.operations import using_forge_operations

    torch.manual_seed(0)
    with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32):
        dit = MOSSDiT(dim=dim, ffn_dim=ffn_dim, num_heads=num_heads, num_layers=num_layers, text_dim=text_dim, latent_channels=latent_channels, fused_qkv=fused_qkv).eval()
    for p in dit.parameters():
        torch.nn.init.normal_(p, std=0.02)
    return dit


def test_text_embedder_and_rope_caches_match_uncached_and_invalidate(monkeypatch):
    from backend.args import dynamic_args
    from backend.sampling.sampling_function import sampling_cleanup

    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", None)
    monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)

    dit = _tiny_moss_dit()
    with torch.inference_mode():
        x = torch.randn(1, 8, 4, 4)
        ctx = torch.randn(1, 5, 16)

        # Baseline with cache disabled via an online hook on text_embedder
        dit.text_embedder.proj.weight_function = [lambda w: w]
        try:
            ref_t1 = dit(x, torch.tensor([0.9]), ctx)
            ref_t2 = dit(x, torch.tensor([0.2]), ctx)
        finally:
            dit.text_embedder.proj.weight_function = []

        dit.clear_caches()
        text_calls = 0
        rope_calls = 0
        orig_text_fwd = dit.text_embedder.forward
        orig_rope = dit.rope

        def count_text(*args, **kwargs):
            nonlocal text_calls
            text_calls += 1
            return orig_text_fwd(*args, **kwargs)

        def count_rope(*args, **kwargs):
            nonlocal rope_calls
            rope_calls += 1
            return orig_rope(*args, **kwargs)

        dit.text_embedder.forward = count_text
        dit.rope = count_rope
        try:
            out_t1 = dit(x, torch.tensor([0.9]), ctx)
            # SLG patches_replace["dit"] must NOT defeat TextEmbedder / RoPE caching
            slg_opts = {"patches_replace": {"dit": {("single_block", 1): lambda a, _e: a}}}
            out_t2 = dit(x, torch.tensor([0.2]), ctx)
            _ = dit(x, torch.tensor([0.5]), ctx, transformer_options=slg_opts)

            assert text_calls == 1 and rope_calls == 1
            assert torch.allclose(out_t1, ref_t1, atol=1e-6)
            assert torch.allclose(out_t2, ref_t2, atol=1e-6)

            # Mutating a text_embedder weight invalidates the cache immediately
            with torch.inference_mode(False), torch.no_grad():
                dit.text_embedder.proj.weight.add_(0.5)
            out_mut = dit(x, torch.tensor([0.9]), ctx)
            assert text_calls == 2
            assert not torch.equal(out_mut, out_t1)

            # sampling_cleanup clears step caches and moss_ref_kv
            dynamic_args.moss_ref_kv = torch.zeros(1)
            fake_unet = SimpleNamespace(list_controlnets=list, model=SimpleNamespace(diffusion_model=dit))
            sampling_cleanup(fake_unet)
            assert dynamic_args.moss_ref_kv is None
            assert len(dit._text_embed_cache) == 0 and len(dit._rope_cache) == 0
        finally:
            dit.text_embedder.forward = orig_text_fwd
            dit.rope = orig_rope


def test_moss_ref_kv_validates_weight_changes_and_frees_on_cleanup(monkeypatch):
    from backend.args import dynamic_args
    from backend.sampling.sampling_function import sampling_cleanup

    dit = _tiny_moss_dit()
    with torch.inference_mode():
        ref1 = torch.randn(1, 8, 2, 2)
        monkeypatch.setattr(dynamic_args, "ref_latents", [ref1])
        monkeypatch.setattr(dynamic_args, "moss_reference_method", "index_timestep_zero_text_start")
        monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)

        prep_calls = 0
        orig_prep = dit.preprocess_refs

        def count_prep(*args, **kwargs):
            nonlocal prep_calls
            prep_calls += 1
            return orig_prep(*args, **kwargs)

        dit.preprocess_refs = count_prep
        x = torch.randn(1, 8, 4, 4)
        ctx = torch.randn(1, 5, 16)
        try:
            out1 = dit(x, torch.tensor([0.8]), ctx)
            out2 = dit(x, torch.tensor([0.4]), ctx)
            assert prep_calls == 1 and isinstance(dynamic_args.moss_ref_kv, torch.Tensor)
            assert (out1 - out2).abs().max() > 1e-5

            # Mutating a DiT block weight (e.g. LoRA switch under cached prompt) invalidates moss_ref_kv
            with torch.inference_mode(False), torch.no_grad():
                dit.layers[0].proj["q"].weight.add_(0.2)
            _ = dit(x, torch.tensor([0.8]), ctx)
            assert prep_calls == 2

            # Swapping reference tensor invalidates moss_ref_kv
            monkeypatch.setattr(dynamic_args, "ref_latents", [torch.randn(1, 8, 2, 2)])
            _ = dit(x, torch.tensor([0.8]), ctx)
            assert prep_calls == 3

            # Cleanup releases GPU ref KV immediately
            fake_unet = SimpleNamespace(list_controlnets=list, model=SimpleNamespace(diffusion_model=dit))
            sampling_cleanup(fake_unet)
            assert dynamic_args.moss_ref_kv is None
        finally:
            dit.preprocess_refs = orig_prep


def test_ai_toolkit_reference_mode_guards_missing_vision_weights(engine, monkeypatch):
    from backend.diffusion_engine import moss_image

    monkeypatch.setattr(moss_image, "opts", SimpleNamespace(moss_do_reference="ai-toolkit"))
    engine.forge_objects.clip = SimpleNamespace(patcher=object(), cond_stage_model=SimpleNamespace(qwen35_9b=SimpleNamespace(has_vision=False)))
    engine.ref_latents = ["img"]

    with pytest.raises(ValueError, match="vision weights"):
        engine.get_learned_conditioning(_prompt("edit the hat"))

    # Moss-Image-Edit does not need vision weights and succeeds cleanly
    monkeypatch.setattr(moss_image, "opts", SimpleNamespace(moss_do_reference="Moss-Image-Edit"))
    engine.get_learned_conditioning(_prompt("edit the hat"))
    assert len(engine.text_processing_engine_qwen.calls) == 1

    # clear_references also clears dynamic_args.moss_ref_kv
    from backend.args import dynamic_args

    dynamic_args.moss_ref_kv = "cached"
    engine.clear_references()
    assert dynamic_args.moss_ref_kv is None and dynamic_args.moss_reference_method is None


def test_moss_diffusers_dir_sharded_transformer_and_language_model_prefix_qwen35_9b(tmp_path, monkeypatch):
    import hashlib
    import json
    import os

    import safetensors.torch

    from backend.loader import replace_state_dict, split_state_dict
    from backend.nn.dit_registry import diffusers_checkpoint_info
    from backend.nn.moss_diffusers import (
        is_moss_diffusers_dir,
        is_sharded_moss_transformer_dir,
    )
    from remi import network_metadata as nm

    # Build a lightweight 2-shard OpenMOSS-Team/MOSS-Image-SFT Diffusers directory
    moss_dir = tmp_path / "Stable-diffusion" / "MOSS-Image-SFT"
    (moss_dir / "transformer").mkdir(parents=True)
    (moss_dir / "text_encoder").mkdir(parents=True)
    (moss_dir / "vae").mkdir(parents=True)
    (moss_dir / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "MOSSImagePipeline",
                "transformer": ["diffusers", "MOSSImageTransformer"],
                "text_encoder": ["transformers", "Qwen3_5Model"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
            }
        ),
        encoding="utf-8",
    )
    (moss_dir / "transformer" / "config.json").write_text(json.dumps({"_class_name": "MOSSImageTransformer"}), encoding="utf-8")
    t_s1 = moss_dir / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors"
    t_s2 = moss_dir / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors"
    safetensors.torch.save_file({"shared_block_modulation.weight": torch.zeros(6 * 256, 4)}, str(t_s1))
    safetensors.torch.save_file(
        {
            "layers.0.proj.ffn_up_gate.weight": torch.zeros(2 * 512, 4),
            "layers.0.proj.q.weight": torch.zeros(256, 256),
            "layers.0.proj.k.weight": torch.zeros(256, 256),
            "layers.0.proj.v.weight": torch.zeros(256, 256),
            "layers.0.proj.o.weight": torch.zeros(256, 256),
        },
        str(t_s2),
    )
    (moss_dir / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "shared_block_modulation.weight": t_s1.name,
                    "layers.0.proj.ffn_up_gate.weight": t_s2.name,
                    "layers.0.proj.q.weight": t_s2.name,
                    "layers.0.proj.k.weight": t_s2.name,
                    "layers.0.proj.v.weight": t_s2.name,
                    "layers.0.proj.o.weight": t_s2.name,
                }
            }
        ),
        encoding="utf-8",
    )

    # Sharded OpenMOSS/Unsloth Qwen3.5-9B using "language_model.*" + "visual.*" (no "model." prefix)
    te_s1 = moss_dir / "text_encoder" / "model-00001-of-00002.safetensors"
    te_s2 = moss_dir / "text_encoder" / "model-00002-of-00002.safetensors"
    safetensors.torch.save_file(
        {
            "language_model.embed_tokens.weight": torch.zeros(8, 4096),
            "language_model.layers.0.linear_attn.A_log": torch.zeros(32),
            "language_model.layers.0.input_layernorm.weight": torch.zeros(4096),
        },
        str(te_s1),
    )
    safetensors.torch.save_file({"visual.merger.linear_fc2.weight": torch.zeros(4096, 16)}, str(te_s2))
    (moss_dir / "text_encoder" / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "language_model.embed_tokens.weight": te_s1.name,
                    "language_model.layers.0.linear_attn.A_log": te_s1.name,
                    "language_model.layers.0.input_layernorm.weight": te_s1.name,
                    "visual.merger.linear_fc2.weight": te_s2.name,
                }
            }
        ),
        encoding="utf-8",
    )

    safetensors.torch.save_file({"decoder.conv_in.weight": torch.zeros(384, 32, 3, 3), "post_quant_conv.weight": torch.zeros(32, 32, 1, 1)}, str(moss_dir / "vae" / "diffusion_pytorch_model.safetensors"))

    assert is_moss_diffusers_dir(moss_dir)
    assert is_sharded_moss_transformer_dir(moss_dir / "transformer")
    arch, primary = diffusers_checkpoint_info(moss_dir)
    assert arch == "moss-image/diffusers" and primary == str(t_s1)

    state_dicts, guess = split_state_dict(str(moss_dir))
    assert "MOSS-Image" in guess.huggingface_repo
    assert guess.unet_config["fused_qkv"] is False
    assert "shared_block_modulation.weight" in state_dicts["transformer"]
    assert "model.language_model.layers.0.linear_attn.A_log" in state_dicts["text_encoder"]
    assert "model.visual.merger.linear_fc2.weight" in state_dicts["text_encoder"]
    assert "decoder.conv_in.weight" in state_dicts["vae"]

    # Standalone sharded transformer folder (e.g. lodestones 8-step DMD) also loads directly
    sharded_sds, sharded_guess = split_state_dict(str(moss_dir / "transformer"))
    assert "MOSS-Image" in sharded_guess.huggingface_repo
    assert "shared_block_modulation.weight" in sharded_sds["transformer"]
    assert sharded_sds["text_encoder"] == {} and sharded_sds["vae"] == {}

    # Standalone Unsloth/OpenMOSS Qwen3.5-9B ("language_model.*" + "visual.*") via replace_state_dict
    sd_override: dict[str, torch.Tensor] = {"text_encoders.qwen35_9b.transformer.old": torch.zeros(1)}
    unsloth_te = {
        "language_model.layers.0.linear_attn.A_log": torch.ones(32),
        "language_model.layers.0.input_layernorm.weight": torch.ones(4096),
        "visual.merger.linear_fc2.weight": torch.ones(4096, 16),
    }
    replace_state_dict(sd_override, unsloth_te, {}, guess, "MOSS-Image-SFT-text_encoder-INT8-ConvRot.safetensors")
    assert "text_encoders.qwen35_9b.transformer.old" not in sd_override
    assert set(sd_override) == {
        "text_encoders.qwen35_9b.transformer.model.language_model.layers.0.linear_attn.A_log",
        "text_encoders.qwen35_9b.transformer.model.language_model.layers.0.input_layernorm.weight",
        "text_encoders.qwen35_9b.transformer.model.visual.merger.linear_fc2.weight",
    }

    # sd_models.list_models lists the Diffusers dir once and classifies it as "moss"
    from remi.testing import webui_state

    with webui_state():
        from modules import sd_models
        from modules.shared import cmd_opts

        ckpt_root = tmp_path / "Stable-diffusion"
        monkeypatch.setattr(sd_models, "model_path", str(ckpt_root))
        monkeypatch.setattr(cmd_opts, "ckpt_dirs", [], raising=False)
        monkeypatch.setattr(sd_models, "checkpoints_list", sd_models.OrderedDict())
        monkeypatch.setattr(sd_models, "checkpoint_aliases", sd_models.OrderedDict())
        monkeypatch.setattr(sd_models.cache, "cached_data_for_file", lambda _sub, _title, _file, fn: fn())
        monkeypatch.setattr(sd_models.hashes, "sha256_from_cache", lambda *_a, **_kw: None)
        monkeypatch.setattr(sd_models.hashes, "sha256", lambda filename, *_a, **_kw: hashlib.sha256(Path(filename).read_bytes()).hexdigest())

        sd_models.list_models()
        listed = {info.name: info for info in sd_models.checkpoints_list.values()}
        assert set(listed) == {"MOSS-Image-SFT"}
        info = listed["MOSS-Image-SFT"]
        assert info.is_diffusers_dir and info.filename == os.path.abspath(str(moss_dir))
        assert nm.detect_arch(info.metadata) == "moss"
        assert info.calculate_shorthash() is not None


@torch.inference_mode()
def test_moss_lora_and_lokr_bidirectional_qkv_and_prefixes():
    from backend.patcher.lora import merge_lora_to_weight
    from modules_forge.packages.comfy.lora import load_lora, model_lora_keys_unet

    def fake_model(fused_qkv: bool):
        dim = 12
        sd = {}
        if fused_qkv:
            sd["diffusion_model.layers.0.proj.qkv.weight"] = torch.zeros(3 * dim, dim)
        else:
            for p in ("q", "k", "v"):
                sd[f"diffusion_model.layers.0.proj.{p}.weight"] = torch.zeros(dim, dim)
        sd["diffusion_model.layers.0.proj.o.weight"] = torch.zeros(dim, dim)
        return SimpleNamespace(
            state_dict=lambda: sd,
            config=SimpleNamespace(huggingface_repo="OpenMOSS-Team/MOSS-Image-SFT"),
            diffusion_model=SimpleNamespace(config={}),
        )

    # 1. Fused proj.qkv LoKr (pmczip / ai-toolkit) onto a SPLIT q/k/v checkpoint via SlicedWeightAdapter
    torch.manual_seed(3)
    w1 = torch.randn(3, 3)
    w2 = torch.randn(12, 4)  # kron(w1, w2) -> [36, 12] = [3*12, 12]
    lokr_sd = {
        "diffusion_model.layers.0.proj.qkv.lokr_w1": w1,
        "diffusion_model.layers.0.proj.qkv.lokr_w2": w2,
        "diffusion_model.layers.0.proj.qkv.alpha": torch.tensor(1.0),
        "transformer.layers.0.proj.o.lora_A.weight": torch.randn(4, 12),
        "transformer.layers.0.proj.o.lora_B.weight": torch.randn(12, 4),
    }
    split_keys = model_lora_keys_unet(fake_model(fused_qkv=False), {})
    patches, remaining = load_lora(lokr_sd, split_keys)
    assert remaining == {}
    expected_full = torch.kron(w1, w2)
    for i, proj in enumerate(("q", "k", "v")):
        key = f"diffusion_model.layers.0.proj.{proj}.weight"
        merged = merge_lora_to_weight([(0.5, patches[key], 1.0, None, None)], torch.zeros(12, 12), key)
        assert torch.allclose(merged, 0.5 * expected_full[i * 12 : (i + 1) * 12], atol=1e-5)

    # 2. Split q/k/v LoRA (bare / base_model.model. / lycoris_ / lora_transformer_) onto a FUSED qkv checkpoint
    a_q = torch.randn(8, 12)
    b_q = torch.randn(12, 8)
    edit_sd = {
        "layers.0.proj.q.lora_A": a_q,
        "layers.0.proj.q.lora_B": b_q,
        "layers.0.proj.q.alpha": torch.tensor(4.0),
        "base_model.model.layers.0.proj.o.lora_A.weight": torch.randn(4, 12),
        "base_model.model.layers.0.proj.o.lora_B.weight": torch.randn(12, 4),
    }
    fused_keys = model_lora_keys_unet(fake_model(fused_qkv=True), {})
    assert "lycoris_layers_0_proj_q" in fused_keys and "lora_transformer_layers_0_proj_o" in fused_keys
    fused_patches, fused_rem = load_lora(edit_sd, fused_keys)
    assert fused_rem == {}
    target_key, offset = next(iter(k for k in fused_patches if isinstance(k, tuple)))
    assert target_key == "diffusion_model.layers.0.proj.qkv.weight" and offset == (0, 0, 12)
    fused_w = merge_lora_to_weight([(1.0, fused_patches[(target_key, offset)], 1.0, offset, None)], torch.zeros(36, 12), target_key)
    assert torch.allclose(fused_w[:12], (4.0 / 8.0) * (b_q @ a_q), atol=1e-5)
    assert not fused_w[12:].any()


def test_unsloth_torchao_qdata_fp8_int8_and_int8_convrot_load_and_run(monkeypatch):
    import json

    import huggingface_guess

    from backend import loader, memory_management, operations
    from backend.args import dynamic_args
    from backend.quant_ops import QuantizedTensor, RowWiseFP8E4M3Layout, TensorWiseINT8Layout
    from backend.state_dict import convert_quantization, detect_quantization

    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", None)
    monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)
    monkeypatch.setattr(dynamic_args, "anima_quant", None)
    monkeypatch.setattr(dynamic_args, "forge_unet_storage_dtype", None)
    monkeypatch.setattr(dynamic_args, "ops", None)

    cpu = torch.device("cpu")
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: cpu)
    monkeypatch.setattr(memory_management, "unet_offload_device", lambda: cpu)
    monkeypatch.setattr(memory_management, "unet_initial_load_device", lambda *_a, **_kw: cpu)
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda *_a, **_kw: True)

    # dim=256 so ConvRot group_size=256 divides every block Linear's in_features cleanly
    ref_dit = _tiny_moss_dit(fused_qkv=False, num_layers=1, dim=256, ffn_dim=256, num_heads=2, text_dim=32, latent_channels=8)
    ref_sd = {k: v.detach().clone().to(torch.bfloat16) for k, v in ref_dit.state_dict().items()}
    block_linear_keys = [k for k in ref_sd if k.startswith("layers.0.proj.") and k.endswith(".weight")]
    assert len(block_linear_keys) == 6

    x = torch.randn(1, 8, 2, 2, dtype=torch.bfloat16)
    t = torch.tensor([0.5], dtype=torch.bfloat16)
    ctx = torch.randn(1, 4, 32, dtype=torch.bfloat16)
    with torch.inference_mode():
        ref_out = ref_dit(x.float(), t.float(), ctx.float())

    # 1. Unsloth MOSS-Image-SFT-FP8 (TorchAO Float8Tensor, per-row scale [N, 1])
    fp8_sd = dict(ref_sd)
    for k in block_linear_keys:
        w = fp8_sd.pop(k)
        stem = k[: -len(".weight")]
        qdata, params = RowWiseFP8E4M3Layout.quantize(w)
        fp8_sd[f"{stem}._weight_qdata"] = qdata
        fp8_sd[f"{stem}._weight_scale"] = params.scale
    fp8_meta = {"unsloth_format": "unsloth_prequant_transformer_state_dict_v1", "unsloth_metadata": json.dumps({"scheme": "fp8", "fp8_granularity": "per_row"})}

    fp8_conv, _ = convert_quantization(fp8_sd, fp8_meta)
    fp8_prefixed = {f"model.diffusion_model.{k}": v for k, v in fp8_conv.items()}
    guess = huggingface_guess.guess(fp8_prefixed)
    assert "MOSS-Image" in guess.huggingface_repo and guess.unet_config["fused_qkv"] is False
    assert detect_quantization(fp8_conv, is_unet=True)["layout"] == "RowWiseFP8E4M3Layout"

    guess.unet_config.update({"text_dim": 32, "latent_channels": 8})
    fp8_model = loader.load_huggingface_component(guess, "transformer", "diffusers", "MOSSImageTransformer", "/unused", fp8_conv).eval()
    q_proj = fp8_model.layers[0].proj["q"]
    assert isinstance(q_proj.weight, QuantizedTensor) and q_proj.weight._qdata.dtype == torch.float8_e4m3fn
    assert q_proj.weight._params.scale.shape == (256, 1)
    assert not isinstance(fp8_model.shared_block_modulation.weight, QuantizedTensor)
    with torch.inference_mode():
        fp8_out = fp8_model(x, t, ctx).float()
    assert torch.nn.functional.cosine_similarity(fp8_out.flatten(), ref_out.flatten(), dim=0) > 0.99

    # LoRA merge + requantize round-trip preserves per-row [256, 1] scaling
    deq_w = q_proj.convert_weight(q_proj.weight)
    q_proj.set_weight(deq_w + 0.01)
    assert isinstance(q_proj.weight, QuantizedTensor) and q_proj.weight._params.scale.shape == (256, 1)

    # 2. Unsloth MOSS-Image-SFT-INT8-ConvRot (TorchAO Int8Tensor + Hadamard group-256)
    cr_sd = dict(ref_sd)
    fqns = []
    for k in block_linear_keys:
        w = cr_sd.pop(k)
        stem = k[: -len(".weight")]
        fqns.append(stem)
        qdata, params = TensorWiseINT8Layout.quantize(w.float(), is_weight=True, per_channel=True, convrot=True, convrot_groupsize=256)
        cr_sd[f"{stem}._weight_qdata"] = qdata
        cr_sd[f"{stem}._weight_scale"] = params.scale.float()
        cr_sd[f"{stem}._weight_zero_point"] = torch.zeros(w.shape[0], 1, dtype=torch.int8)
    cr_meta = {
        "unsloth_format": "unsloth_prequant_transformer_state_dict_v2",
        "unsloth_metadata": json.dumps(
            {
                "scheme": "int8",
                "activation_rotation": "convrot_hadamard_v1",
                "activation_rotation_group": 256,
                "activation_rotation_fqns": fqns,
            }
        ),
    }
    cr_conv, _ = convert_quantization(cr_sd, cr_meta)
    assert detect_quantization(cr_conv, is_unet=True)["layout"] == "TensorWiseINT8Layout"
    cr_model = loader.load_huggingface_component(guess, "transformer", "diffusers", "MOSSImageTransformer", "/unused", cr_conv).eval()
    cr_q = cr_model.layers[0].proj["q"]
    assert isinstance(cr_q.weight, QuantizedTensor) and cr_q.weight._params.convrot is True and cr_q.weight._params.convrot_groupsize == 256
    with torch.inference_mode():
        cr_out = cr_model(x, t, ctx).float()
    assert torch.nn.functional.cosine_similarity(cr_out.flatten(), ref_out.flatten(), dim=0) > 0.99
    # Verify Hadamard rotation is actually active: dequantizing without convrot destroys weight alignment
    w_rot_deq = TensorWiseINT8Layout.dequantize(cr_q.weight._qdata, cr_q.weight._params).float()
    w_unrot_deq = cr_q.weight._qdata.float() * cr_q.weight._params.scale.float()
    w_ref = ref_sd["layers.0.proj.q.weight"].float()
    assert torch.nn.functional.cosine_similarity(w_rot_deq.flatten(), w_ref.flatten(), dim=0) > 0.999
    assert torch.nn.functional.cosine_similarity(w_unrot_deq.flatten(), w_ref.flatten(), dim=0) < 0.25

    # 3. Asymmetric TorchAO INT8 (non-zero zero_point) safely dequantizes instead of dropping zp
    asym_sd = {
        "layers.0.proj.q._weight_qdata": torch.tensor([[10, -2]], dtype=torch.int8),
        "layers.0.proj.q._weight_scale": torch.tensor([[0.5]], dtype=torch.float32),
        "layers.0.proj.q._weight_zero_point": torch.tensor([[2]], dtype=torch.int8),
    }
    asym_conv, _ = convert_quantization(asym_sd, {})
    assert "layers.0.proj.q.comfy_quant" not in asym_conv
    assert torch.allclose(asym_conv["layers.0.proj.q.weight"].float(), torch.tensor([[4.0, -2.0]]), atol=1e-2)
    del operations


def test_moss_on_the_fly_quant_and_grayscale_reference_expansion(monkeypatch):
    from backend.diffusion_engine.moss_image import MOSSImage as MOSSImageEngine
    from backend.nn.anima_quant import (
        keep_sensitive_weights_precise,
        scale_fp8_state_dict,
        should_keep_sensitive_weights_precise,
        should_quantize_on_load,
    )
    from backend.operations import using_forge_operations
    from modules import shared

    monkeypatch.setattr(shared, "opts", SimpleNamespace(reference_max_side=1024))

    # 1. On-the-fly FP8 keeps MOSS-Image embedders, shared AdaLN, head & norms precise
    assert should_keep_sensitive_weights_precise("MOSSImageTransformer", torch.float8_e4m3fn, torch.bfloat16) is True
    assert should_quantize_on_load("scaled_fp8", "MOSSImageTransformer", None, False, torch.bfloat16) is True
    assert should_quantize_on_load("int8_convrot", "MOSSImageTransformer", None, False, torch.bfloat16) is True

    with using_forge_operations(device=torch.device("cpu"), dtype=torch.float8_e4m3fn, manual_cast_enabled=True):
        from backend.nn.moss_image import MOSSImage as MOSSDiT

        fp8_dit = MOSSDiT(dim=32, ffn_dim=64, num_heads=2, num_layers=1, text_dim=16, latent_channels=8)
    kept = keep_sensitive_weights_precise(fp8_dit, torch.bfloat16)
    assert kept > 0
    assert fp8_dit.video_embedder.weight.dtype == torch.bfloat16
    assert fp8_dit.text_embedder.proj.weight.dtype == torch.bfloat16
    assert fp8_dit.shared_block_modulation.weight.dtype == torch.bfloat16
    assert fp8_dit.final_linear_video.weight.dtype == torch.bfloat16
    assert fp8_dit.layers[0].proj["q"].weight.dtype == torch.float8_e4m3fn

    # 2. On-the-fly scaled FP8 uses per-row float8_e4m3fn_rowwise on MOSS-Image layers
    bf16_dit = _tiny_moss_dit(num_layers=1, dim=32, ffn_dim=64, num_heads=2, text_dim=16, latent_channels=8)
    sd = {k: v.detach().clone().to(torch.bfloat16) for k, v in bf16_dit.state_dict().items()}
    count = scale_fp8_state_dict(sd, fp8_matmul=False, device=torch.device("cpu"))
    assert count == 6
    assert sd["layers.0.proj.q.weight"].dtype == torch.float8_e4m3fn
    assert sd["layers.0.proj.q.weight_scale"].shape == (32, 1)
    assert "shared_block_modulation.comfy_quant" not in sd

    # 3. encode_vision safely expands 1-channel grayscale reference images to 3 channels
    seen_vae_shapes = []
    eng = MOSSImageEngine.__new__(MOSSImageEngine)
    eng.forge_objects = SimpleNamespace(
        vae=SimpleNamespace(
            encode=lambda img: seen_vae_shapes.append(tuple(img.shape)) or torch.zeros(1, 32, 2, 2),
            first_stage_model=SimpleNamespace(process_in=lambda x: x),
        )
    )
    eng.model_config = SimpleNamespace(latent_format=SimpleNamespace(latent_channels=128))
    vision, latent = eng.encode_vision(torch.zeros(1, 32, 32, 1))
    assert vision.shape[-1] == 3 and seen_vae_shapes[0][-1] == 3 and latent.shape[1] == 128


def test_moss_reference_memory_ordering_and_ref_kv_reservation(engine, monkeypatch):
    from backend import memory_management
    from backend.args import dynamic_args
    from backend.diffusion_engine import moss_image
    from backend.sampling.sampling_function import _reference_inference_memory

    # 1. VAE encode_vision runs BEFORE loading the 9B CLIP patcher onto GPU
    events: list[str] = []
    monkeypatch.setattr(moss_image, "opts", SimpleNamespace(moss_do_reference="Moss-Image-Edit"))
    monkeypatch.setattr(memory_management, "load_model_gpu", lambda _m: events.append("load_clip"))
    orig_encode = engine.encode_vision
    engine.encode_vision = lambda img: (events.append("encode_vision"), orig_encode(img))[1]
    engine.ref_latents = ["r1", "r2"]
    engine.get_learned_conditioning(_prompt("edit the sky"))
    assert events == ["encode_vision", "encode_vision", "load_clip"]

    # 2. sampling_prepare reserves MOSS ref_kv memory so idle Qwen3.5-9B is evicted before sampling
    dit = _tiny_moss_dit(num_layers=4, dim=64, ffn_dim=64, num_heads=2, text_dim=16, latent_channels=8)
    fake_unet = SimpleNamespace(model=SimpleNamespace(diffusion_model=dit, computation_dtype=torch.bfloat16))
    monkeypatch.setattr(dynamic_args, "moss", True)
    monkeypatch.setattr(dynamic_args, "krea2", False)
    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index_timestep_zero_text_start")
    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.empty(1, 8, 64, 64), torch.empty(1, 8, 78, 52)])
    reserved = _reference_inference_memory(fake_unet, [1, 8, 32, 32])
    expected_kv = 1 * 4 * 2 * (64 * 64 + 78 * 52) * 64 * 2
    assert reserved == int(expected_kv * 1.5) + 512 * 1024 * 1024

    # Non-KV modes and empty refs reserve 0
    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index")
    assert _reference_inference_memory(fake_unet, [1, 8, 32, 32]) == 0
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    assert _reference_inference_memory(fake_unet, [1, 8, 32, 32]) == 0

    # 3. Krea-2 reference memory estimation scales with reference tokens + attention bias
    monkeypatch.setattr(dynamic_args, "moss", False)
    monkeypatch.setattr(dynamic_args, "krea2", True)
    krea_unet = SimpleNamespace(model=SimpleNamespace(diffusion_model=SimpleNamespace(patch=2), computation_dtype=torch.bfloat16))
    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.empty(1, 16, 64, 96)])
    assert _reference_inference_memory(krea_unet, [1, 16, 1, 64, 96]) > 50 * 1024 * 1024


def _synthetic_adapter_sd(width: int, *, taps: tuple[int, ...] = (-1,), with_sink: bool = False, seed: int = 0) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    gen = torch.Generator().manual_seed(seed)
    d_in = width * len(taps)
    sd: dict[str, torch.Tensor] = {
        "weight": torch.randn(d_in, 4096, generator=gen, dtype=torch.float16) * 0.02,
        "mean_in": torch.randn(d_in, generator=gen, dtype=torch.float32) * 0.1,
        "std_in": torch.rand(d_in, generator=gen, dtype=torch.float32) + 0.5,
        "mean_out": torch.randn(4096, generator=gen, dtype=torch.float32) * 0.1,
        "std_out": torch.rand(4096, generator=gen, dtype=torch.float32) + 0.5,
    }
    meta = {"format": "potatoforge_moss_encoder_projection_v1"}
    if taps == (-1,) and not with_sink:
        meta["source_layer"] = "last_normalized"
        meta["target_layer"] = "last_normalized"
    else:
        meta["taps"] = ",".join(str(t) for t in taps)
    if with_sink:
        sd["sink"] = torch.randn(4096, generator=gen, dtype=torch.float32)
    return sd, meta


def _synthetic_qwen35_sd(hidden_size: int, prefix: str = "model.language_model.") -> dict[str, torch.Tensor]:
    num_v_heads = 32 if hidden_size >= 2560 else 16
    sd = {
        f"{prefix}embed_tokens.weight": torch.zeros(16, hidden_size),
        f"{prefix}layers.0.linear_attn.A_log": torch.zeros(num_v_heads),
        f"{prefix}layers.0.input_layernorm.weight": torch.ones(hidden_size),
        f"{prefix}norm.weight": torch.ones(hidden_size),
    }
    for i in range(1, 20):
        sd[f"{prefix}layers.{i}.input_layernorm.weight"] = torch.ones(hidden_size)
    return sd


def test_moss_smaller_encoder_adapter_detection_validation_and_projection():
    from backend.nn.moss_encoder_adapter import (
        MOSS_TEXT_DIM,
        QWEN35_STUDENT_SPECS,
        MossEncoderProjection,
        Qwen35Student,
        build_qwen35_student_config,
        detect_qwen35_hidden_size,
        extract_adapter_from_state_dict,
        is_moss_encoder_adapter,
        is_qwen35_student_state_dict,
        normalize_qwen35_student_key,
        pack_adapter_state_dict,
        parse_taps,
        qwen35_size_name,
        validate_qwen35_adapter_pair,
    )

    assert qwen35_size_name(4096) == "9B"
    assert qwen35_size_name(2560) == "4B"
    assert qwen35_size_name(2048) == "2B"
    assert qwen35_size_name(1024) == "0.8B"
    assert qwen35_size_name(512) == "512d"

    # 1. PotatoForge single-tap (0.8B / 2B / 4B) and cyberlangke 6-tap + sink
    for hidden_size, spec in QWEN35_STUDENT_SPECS.items():
        student_sd = _synthetic_qwen35_sd(hidden_size, prefix="language_model.")
        assert detect_qwen35_hidden_size(student_sd) == hidden_size
        assert is_qwen35_student_state_dict(student_sd)
        cfg = build_qwen35_student_config(hidden_size)
        assert cfg.hidden_size == hidden_size and cfg.num_hidden_layers == spec.num_hidden_layers

        pf_sd, pf_meta = _synthetic_adapter_sd(hidden_size)
        assert is_moss_encoder_adapter(pf_sd, pf_meta)
        proj = MossEncoderProjection(pf_sd, pf_meta)
        assert proj.student_hidden_size == hidden_size and not proj.has_sink and not proj.is_multi_tap
        layer_arg, gather_order = proj.comfy_tap_plan(spec.num_hidden_layers)
        assert layer_arg == "last" and gather_order is None

        feats = torch.randn(2, 5, hidden_size)
        got = proj.project(feats)
        ref = (((feats.float() - pf_sd["mean_in"]) / pf_sd["std_in"]) @ pf_sd["weight"].float() * pf_sd["std_out"] + pf_sd["mean_out"]).half().float()
        assert got.shape == (2, 5, MOSS_TEXT_DIM)
        torch.testing.assert_close(got, ref)

        # Cyberlangke 6-tap + sink
        taps = (2, 4, 8, 12, 16, -1)
        cy_sd, cy_meta = _synthetic_adapter_sd(hidden_size, taps=taps, with_sink=True, seed=7)
        assert is_moss_encoder_adapter(cy_sd, cy_meta)
        cy_proj = MossEncoderProjection(cy_sd, cy_meta)
        assert cy_proj.has_sink and cy_proj.is_multi_tap and cy_proj.taps == taps
        inner_layers, gather = cy_proj.comfy_tap_plan(spec.num_hidden_layers)
        assert inner_layers == [2, 4, 8, 12, 16] and gather == (0, 1, 2, 3, 4, 5)

        multi_feats = torch.randn(2, 6, 4, hidden_size)
        got_multi = cy_proj.project(multi_feats, gather_order=gather)
        assert got_multi.shape == (2, 4, MOSS_TEXT_DIM)
        # Token 0 matches teacher sink vector exactly; remaining tokens match projected body
        torch.testing.assert_close(got_multi[0, 0], cy_sd["sink"])
        torch.testing.assert_close(got_multi[1, 0], cy_sd["sink"])
        flat_body = multi_feats.permute(0, 2, 1, 3).reshape(2, 4, 6 * hidden_size)[:, 1:, :]
        ref_body = (((flat_body.float() - cy_sd["mean_in"]) / cy_sd["std_in"]) @ cy_sd["weight"].float() * cy_sd["std_out"] + cy_sd["mean_out"]).half().float()
        torch.testing.assert_close(got_multi[:, 1:, :], ref_body)
        # Single-token edge case with sink
        got_one = cy_proj.project(multi_feats[:, :, :1, :], gather_order=gather)
        torch.testing.assert_close(got_one[:, 0, :], cy_sd["sink"].unsqueeze(0).expand(2, -1))

    # 2. Unsorted taps and taps omitting -1 remap via gather_order
    u_sd, u_meta = _synthetic_adapter_sd(1024, taps=(16, 4, 8), with_sink=False)
    u_proj = MossEncoderProjection(u_sd, u_meta)
    inner, gather = u_proj.comfy_tap_plan(24)
    assert inner == [4, 8, 16] and gather == (2, 0, 1)  # captured=[4,8,16,24]
    captured = torch.stack([torch.full((1, 2, 1024), float(v)) for v in (4, 8, 16, 24)], dim=1)
    assert u_proj.project(captured, gather_order=gather).shape == (1, 2, MOSS_TEXT_DIM)

    # 3. Normalization drops visual/mtp/lm_head and preserves backbone layers + norm
    assert normalize_qwen35_student_key("visual.blocks.0.weight") is None
    assert normalize_qwen35_student_key("model.visual.merger.weight") is None
    assert normalize_qwen35_student_key("model.mtp.0.weight") is None
    assert normalize_qwen35_student_key("lm_head.weight") is None
    assert normalize_qwen35_student_key("layers.0.input_layernorm.weight") == "model.language_model.layers.0.input_layernorm.weight"
    assert normalize_qwen35_student_key("model.norm.weight") == "model.language_model.norm.weight"
    assert normalize_qwen35_student_key("language_model.norm.weight") == "model.language_model.norm.weight"

    # 4. Pack/extract round-trip
    pf_sd, pf_meta = _synthetic_adapter_sd(2560)
    packed = pack_adapter_state_dict(pf_sd, pf_meta, source_path="/adapters/4b.safetensors")
    extracted = extract_adapter_from_state_dict(packed)
    assert extracted is not None and not packed
    ext_tensors, ext_meta = extracted
    assert set(ext_tensors) == set(pf_sd) and ext_meta["_source_path"] == "/adapters/4b.safetensors"

    # 5. Pair validation & corrupt adapter rejection
    assert validate_qwen35_adapter_pair(4096, None, num_layers=32) is None
    with pytest.raises(ValueError, match="requires a matching projection adapter"):
        validate_qwen35_adapter_pair(2560, None, num_layers=32)
    with pytest.raises(ValueError, match=r"native Qwen3\.5-9B encoder needs no adapter"):
        validate_qwen35_adapter_pair(4096, (pf_sd, pf_meta), num_layers=32)
    with pytest.raises(ValueError, match="mismatch"):
        validate_qwen35_adapter_pair(2048, (pf_sd, pf_meta), num_layers=24)

    bad_std = {**pf_sd, "std_in": torch.zeros(2560)}
    with pytest.raises(ValueError, match="strictly positive"):
        MossEncoderProjection(bad_std, pf_meta)
    bad_nan = {**pf_sd, "weight": torch.full((2560, 4096), float("nan"))}
    with pytest.raises(ValueError, match="NaN or Inf"):
        MossEncoderProjection(bad_nan, pf_meta)
    with pytest.raises(ValueError, match="Unsupported MOSS encoder adapter format"):
        MossEncoderProjection(pf_sd, {"format": "wrong_format"})
    with pytest.raises(ValueError, match="last_normalized"):
        MossEncoderProjection(pf_sd, {**pf_meta, "source_layer": "penultimate"})
    with pytest.raises(ValueError, match="out of range"):
        u_proj.comfy_tap_plan(10)
    with pytest.raises(ValueError, match="invalid taps"):
        parse_taps("2,abc")
    assert not is_moss_encoder_adapter({"foo": torch.zeros(1)})
    assert not is_moss_encoder_adapter({**pf_sd, "weight": torch.zeros(2560, 2048)}, pf_meta)
    with pytest.raises(ValueError, match=r"Unsupported Qwen3\.5 student hidden size"):
        build_qwen35_student_config(999)

    # 6. Additional structural & validation edge cases for high coverage
    assert detect_qwen35_hidden_size({"layers.0.linear_attn.A_log": torch.zeros(16), "embed_tokens.weight": torch.zeros(4, 1024)}) == 1024
    assert detect_qwen35_hidden_size({"foo": torch.zeros(1)}) is None
    assert normalize_qwen35_student_key("model.lm_head.weight") is None
    assert normalize_qwen35_student_key("model.visual.x") is None
    assert normalize_qwen35_student_key("model.language_model.visual.x") is None
    assert parse_taps([2, 4, -1]) == (2, 4, -1)
    with pytest.raises(ValueError, match="empty taps"):
        parse_taps(" , ")
    with pytest.raises(ValueError, match="cannot be empty"):
        parse_taps([])
    assert not is_moss_encoder_adapter("not_a_mapping")
    assert not is_moss_encoder_adapter({**pf_sd, "weight": torch.zeros(2560)})
    assert not is_moss_encoder_adapter({**pf_sd, "mean_in": torch.zeros(10)})
    assert not is_moss_encoder_adapter({**pf_sd, "sink": torch.zeros(10)})
    assert not is_moss_encoder_adapter(pf_sd, {"format": "other"})
    assert not is_moss_encoder_adapter({**pf_sd, "weight": torch.zeros(3000, 4096), "mean_in": torch.zeros(3000), "std_in": torch.ones(3000)}, {"taps": "bad"})
    assert not is_moss_encoder_adapter({**pf_sd, "weight": torch.zeros(3000, 4096), "mean_in": torch.zeros(3000), "std_in": torch.ones(3000)}, {})
    assert extract_adapter_from_state_dict({"a": torch.zeros(1)}) is None

    with pytest.raises(ValueError, match="missing required tensors"):
        MossEncoderProjection({"weight": pf_sd["weight"]}, pf_meta)
    with pytest.raises(ValueError, match="floating-point"):
        MossEncoderProjection({**pf_sd, "weight": torch.zeros(2560, 4096, dtype=torch.int8)}, pf_meta)
    with pytest.raises(ValueError, match="weight must have shape"):
        MossEncoderProjection({**pf_sd, "weight": torch.zeros(2560, 2048)}, pf_meta)
    with pytest.raises(ValueError, match="mean_in"):
        MossEncoderProjection({**pf_sd, "mean_in": torch.zeros(10)}, pf_meta)
    with pytest.raises(ValueError, match="mean_out"):
        MossEncoderProjection({**pf_sd, "mean_out": torch.zeros(10)}, pf_meta)
    with pytest.raises(ValueError, match="sink"):
        MossEncoderProjection({**pf_sd, "sink": torch.zeros(10)}, pf_meta)
    with pytest.raises(ValueError, match=r"does not match Qwen3\.5"):
        MossEncoderProjection({**pf_sd, "weight": torch.zeros(3000, 4096), "mean_in": torch.zeros(3000), "std_in": torch.ones(3000)}, {"format": "potatoforge_moss_encoder_projection_v1"})

    with pytest.raises(ValueError, match="Expected 3D or 4D"):
        u_proj.project(torch.zeros(2, 1024))
    with pytest.raises(ValueError, match="expects 3072 features"):
        u_proj.project(torch.zeros(1, 2, 1024))
    with pytest.raises(ValueError, match="non-finite features"):
        u_proj.project(torch.full((1, 2, 3072), float("nan")))
    overflow_proj = MossEncoderProjection({**pf_sd, "weight": torch.full((2560, 4096), 1e4)}, pf_meta)
    with pytest.raises(ValueError, match="non-finite values"):
        overflow_proj.project(torch.full((1, 2, 2560), 1e4))

    # 7. Qwen35Student construction, forward delegation, and _apply device cache clearing
    from backend.nn import moss_encoder_adapter as mea

    orig_transformer = mea.Qwen35Transformer
    seen_forward = []

    class _TinyTransformer(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg

        def forward(self, input_ids, **kwargs):
            seen_forward.append((tuple(input_ids.shape), kwargs.get("intermediate_output")))
            return torch.zeros(1, 2, self.cfg.hidden_size), None

    mea.Qwen35Transformer = _TinyTransformer
    try:
        student = Qwen35Student(hidden_size=1024)
        assert student.num_layers == 24 and student.student_hidden_size == 1024 and student.has_vision is False
        student.moss_encoder_adapter = u_proj
        u_proj._device_cache["fake"] = {"weight": torch.zeros(1)}
        student.to("cpu")
        assert u_proj._device_cache == {}
        out_x, out_inter = student(torch.zeros(1, 2, dtype=torch.long), intermediate_output=[2, 4])
        assert out_x.shape == (1, 2, 1024) and out_inter is None and seen_forward[-1] == ((1, 2), [2, 4])
    finally:
        mea.Qwen35Transformer = orig_transformer


def test_moss_smaller_encoder_loader_order_independence_engine_and_vision_guard(engine, monkeypatch, tmp_path):
    from backend import loader
    from backend.diffusion_engine import moss_image
    from backend.nn.moss_encoder_adapter import MossEncoderProjection, is_moss_encoder_adapter
    from backend.text_processing.engines import Qwen359BEngine

    moss_guess = SimpleNamespace(
        huggingface_repo="OpenMOSS-Team/MOSS-Image-SFT",
        text_encoder_key_prefix=["text_encoders."],
        vae_key_prefix=["vae."],
    )
    anima_guess = SimpleNamespace(
        huggingface_repo="circlestone-labs/Anima",
        text_encoder_key_prefix=["text_encoders."],
        vae_key_prefix=["vae."],
    )

    student_4b = _synthetic_qwen35_sd(2560, prefix="model.language_model.")
    adapter_4b, meta_4b = _synthetic_adapter_sd(2560, taps=(2, 4, 8, 12, 16, -1), with_sink=True)
    assert is_moss_encoder_adapter(adapter_4b, meta_4b)

    # 1. Both module orders ([encoder, adapter] and [adapter, encoder]) produce identical packed state_dict
    sd_order_a: dict[str, torch.Tensor] = {}
    loader.replace_state_dict(sd_order_a, dict(student_4b), {}, moss_guess, "qwen35_4b.safetensors")
    loader.replace_state_dict(sd_order_a, dict(adapter_4b), meta_4b, moss_guess, "qwen35_4b_linear.safetensors")

    sd_order_b: dict[str, torch.Tensor] = {}
    loader.replace_state_dict(sd_order_b, dict(adapter_4b), meta_4b, moss_guess, "qwen35_4b_linear.safetensors")
    loader.replace_state_dict(sd_order_b, dict(student_4b), {}, moss_guess, "qwen35_4b.safetensors")

    assert set(sd_order_a) == set(sd_order_b)
    assert "text_encoders.qwen35_9b.transformer.model.language_model.layers.0.input_layernorm.weight" in sd_order_a
    assert "text_encoders.qwen35_9b.transformer.moss_encoder_adapter.weight" in sd_order_a
    assert "text_encoders.qwen35_9b.transformer.moss_encoder_adapter.__meta__" in sd_order_a

    # 2. Adapter selected with 9B is preserved so load_huggingface_component rejects it clearly
    sd_9b_bad: dict[str, torch.Tensor] = {}
    loader.replace_state_dict(sd_9b_bad, dict(adapter_4b), meta_4b, moss_guess, "qwen35_4b_linear.safetensors")
    loader.replace_state_dict(sd_9b_bad, _synthetic_qwen35_sd(4096), {}, moss_guess, "qwen35_9b.safetensors")
    assert "text_encoders.qwen35_9b.transformer.moss_encoder_adapter.weight" in sd_9b_bad

    # 3. Anima-3.8B routing of Qwen3.5-4B remains untouched
    sd_anima: dict[str, torch.Tensor] = {}
    loader.replace_state_dict(sd_anima, dict(student_4b), {}, anima_guess, "qwen35_4b.safetensors")
    assert any(k.startswith("text_encoders.qwen35_4b.transformer.") for k in sd_anima)
    assert not any(k.startswith("text_encoders.qwen35_9b.") for k in sd_anima)

    # 4. Qwen359BEngine runs multi-tap projection automatically and tracks adapter swaps
    class _FakeTokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2, 3]}

        def get_vocab(self):
            return {"a": 1, "b": 2, "c": 3}

    class _FakeStudentTE(torch.nn.Module):
        def __init__(self, adapter, num_layers=32, hidden=2560):
            super().__init__()
            self.num_layers = num_layers
            self.has_vision = False
            self.moss_encoder_adapter = adapter
            self._hidden = hidden
            self.seen_intermediate = None

        def get_input_embeddings(self):
            return torch.nn.Embedding(16, self._hidden)

        def forward(self, input_ids, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None, **kwargs):
            self.seen_intermediate = intermediate_output
            seq_len = embeds.shape[1]
            if isinstance(intermediate_output, list):
                n_cap = len(intermediate_output) + 1
                inter = torch.randn(embeds.shape[0], n_cap, seq_len, self._hidden, device=embeds.device)
                return inter[:, -1], inter
            out = torch.randn(embeds.shape[0], seq_len, self._hidden, device=embeds.device)
            return out, None

    monkeypatch.setattr("backend.memory_management.text_encoder_device", lambda: torch.device("cpu"))

    proj_multi = MossEncoderProjection(adapter_4b, meta_4b)
    fake_te = _FakeStudentTE(proj_multi)
    q_engine = Qwen359BEngine(fake_te, _FakeTokenizer())
    conds = q_engine(["hello world"])
    assert fake_te.seen_intermediate == [2, 4, 8, 12, 16]
    assert len(conds) == 1 and conds[0].shape[-1] == 4096
    torch.testing.assert_close(conds[0][0], adapter_4b["sink"])

    # Hot-swap to PotatoForge single-tap adapter updates SDClipModel layer cleanly
    pf_sd, pf_meta = _synthetic_adapter_sd(2560)
    fake_te.moss_encoder_adapter = MossEncoderProjection(pf_sd, pf_meta)
    conds_pf = q_engine(["hello world"])
    assert fake_te.seen_intermediate is None
    assert len(conds_pf) == 1 and conds_pf[0].shape[-1] == 4096

    # 5. Vision-mode guard reports text-only smaller encoder explicitly
    monkeypatch.setattr(moss_image, "opts", SimpleNamespace(moss_do_reference="ai-toolkit"))
    engine.forge_objects.clip.cond_stage_model = SimpleNamespace(qwen35_9b=SimpleNamespace(has_vision=False, moss_encoder_adapter=proj_multi))
    engine.ref_latents = ["r1"]
    with pytest.raises(ValueError, match=r"Qwen3\.5-4B smaller-encoder adapter is text-only"):
        engine.get_learned_conditioning(_prompt("edit the hat"))

    # 6. models/moss_encoder_adapters discovery in remi.networks.module_roots
    from modules import paths
    from remi import networks

    adapters_dir = tmp_path / "moss_encoder_adapters"
    adapters_dir.mkdir()
    monkeypatch.setattr(paths, "models_path", str(tmp_path))
    roots = networks.module_roots()
    assert str(adapters_dir.resolve()) in [str(Path(p).resolve()) for p in roots["text_encoders"]]


def test_moss_color_depth_concat_control_widens_unpatches_and_runs_with_refs(monkeypatch):
    """MOSS Color/Depth concat control LoRA (ComfyUI PR #17206): widens video_embedder
    from 128 -> 384 (including inplace mode), unpatches back to 128 cleanly, assembles
    independent Color + Depth slots with weights and step windows, and runs MOSSImage
    forward both with and without reference latents."""
    import importlib
    import sys

    from backend.args import dynamic_args
    from backend.nn import moss_control
    from backend.nn.moss_diffusers import moss_lora_key_map
    from backend.nn.moss_image import MOSSImage as MOSSModel
    from backend.operations import using_forge_operations
    from backend.patcher.unet import UnetPatcher
    from modules_forge.packages.comfy.lora import load_lora

    lora_dir = str(Path(__file__).resolve().parents[1] / "extensions-builtin" / "sd_forge_lora")
    if lora_dir not in sys.path:
        sys.path.insert(0, lora_dir)
    networks = importlib.import_module("networks")

    torch.manual_seed(0)
    with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32):
        dit = MOSSModel(dim=64, ffn_dim=128, num_heads=4, num_layers=2, text_dim=32, latent_channels=128, fused_qkv=False).eval()
    for p in dit.parameters():
        torch.nn.init.normal_(p, std=0.02)
    wrapper = torch.nn.Module()
    wrapper.diffusion_model = dit
    wrapper.computation_dtype = torch.float32
    unet = UnetPatcher(wrapper, load_device=torch.device("cpu"), offload_device=torch.device("cpu"), weight_inplace_update=True)

    # Synthetic moss_image_color_depth_control.safetensors (hayate_lora_format + 384-ch video_embedder)
    ve_w = torch.randn(64, 384) * 0.02
    ve_b = torch.randn(64) * 0.02
    ctrl_lora = {
        "video_embedder.weight": ve_w.clone(),
        "video_embedder.bias": ve_b.clone(),
        "layers.0.proj.q.lora_A.weight": torch.randn(4, 64) * 0.01,
        "layers.0.proj.q.lora_B.weight": torch.randn(64, 4) * 0.01,
    }
    meta = {"hayate_lora_format": "1", "alpha": "8"}
    assert moss_control.is_moss_concat_control_lora(ctrl_lora, meta)
    assert moss_control.is_moss_concat_control_lora(list(ctrl_lora.keys()), meta)
    assert not moss_control.is_moss_concat_control_lora({**ctrl_lora, "shared_block_modulation.weight": torch.zeros(1)}, meta)

    networks.process_moss(ctrl_lora, metadata=meta)
    assert "diffusion_model.video_embedder.set_weight" in ctrl_lora
    assert "diffusion_model.video_embedder.bias.set_weight" in ctrl_lora
    assert ctrl_lora["layers.0.proj.q.alpha"].item() == pytest.approx(8.0)

    key_map = moss_lora_key_map(wrapper.state_dict())
    patches, unmatched = load_lora(ctrl_lora, key_map)
    assert not unmatched
    assert "diffusion_model.video_embedder.weight" in patches
    assert "diffusion_model.video_embedder.bias" in patches

    patched_unet = unet.clone()
    patched_unet.add_patches(patches, strength_patch=1.0)
    assert moss_control.extra_channels(unet) == 0
    assert moss_control.extra_channels(patched_unet) == 256

    # Patch in-place onto model, verify shape widened [64, 128] -> [64, 384]
    patched_unet.patch_model(device_to=torch.device("cpu"))
    assert tuple(dit.video_embedder.weight.shape) == (64, 384)
    torch.testing.assert_close(dit.video_embedder.weight, ve_w)
    torch.testing.assert_close(dit.video_embedder.bias, ve_b)

    # Assemble dual Color + Depth concat slots with step window & strength
    x_noisy = torch.randn(2, 128, 4, 4)
    color_lat = torch.full((1, 128, 2, 2), 0.5)
    depth_lat = torch.full((1, 128, 4, 4), -0.25)
    slots = {
        "color": moss_control.ConcatSlot(latent=color_lat, strength=0.8, start_percent=0.0, end_percent=0.5),
        "depth": moss_control.ConcatSlot(latent=depth_lat, strength=1.0, start_percent=0.2, end_percent=1.0),
    }
    c_mid, def_mid = moss_control.assemble_concat_condition(slots, x_noisy, step_percent=0.3)
    assert not def_mid and tuple(c_mid.shape) == (2, 256, 4, 4)
    torch.testing.assert_close(c_mid[:, :128], torch.full((2, 128, 4, 4), 0.4))
    torch.testing.assert_close(c_mid[:, 128:], torch.full((2, 128, 4, 4), -0.25))

    # Past color end_percent: color slot drops cleanly to zeros while depth stays active
    c_late, def_late = moss_control.assemble_concat_condition(slots, x_noisy, step_percent=0.8)
    assert not def_late
    torch.testing.assert_close(c_late[:, :128], torch.zeros(2, 128, 4, 4))
    torch.testing.assert_close(c_late[:, 128:], torch.full((2, 128, 4, 4), -0.25))

    # Fallback raw 256-ch tensor and empty zeros default
    raw_fb = torch.ones(1, 256, 2, 2)
    c_fb, def_fb = moss_control.assemble_concat_condition(None, x_noisy, fallback=raw_fb)
    assert not def_fb and torch.equal(c_fb, torch.ones(2, 256, 4, 4))
    c_zero, def_zero = moss_control.assemble_concat_condition(None, x_noisy)
    assert def_zero and torch.equal(c_zero, torch.zeros(2, 256, 4, 4))

    # Forward pass with 384-ch input AND 128-ch reference latents (padded automatically)
    ctx = torch.randn(2, 5, 32)
    t = torch.tensor([500.0, 500.0])
    x_384 = torch.cat([x_noisy, c_mid], dim=1)
    with torch.inference_mode():
        out_plain = dit(x_384, t, ctx)
        assert tuple(out_plain.shape) == (2, 128, 4, 4) and torch.isfinite(out_plain).all()

        monkeypatch.setattr(dynamic_args, "ref_latents", [torch.randn(1, 128, 2, 2)])
        monkeypatch.setattr(dynamic_args, "moss_reference_method", "index_timestep_zero_isolated")
        monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)
        out_kv = dit(x_384, t, ctx)
        assert tuple(out_kv.shape) == (2, 128, 4, 4) and torch.isfinite(out_kv).all()

        monkeypatch.setattr(dynamic_args, "moss_kv_cache", False)
        out_joint = dit(x_384, t, ctx)
        assert tuple(out_joint.shape) == (2, 128, 4, 4) and torch.isfinite(out_joint).all()
        monkeypatch.setattr(dynamic_args, "moss_kv_cache", True)
        monkeypatch.setattr(dynamic_args, "ref_latents", [])
        monkeypatch.setattr(dynamic_args, "moss_reference_method", None)
        monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)

    # Unpatch restores original [64, 128] shape cleanly even after inplace_update=True
    patched_unet.unpatch_model(device_to=torch.device("cpu"))
    assert tuple(dit.video_embedder.weight.shape) == (64, 128)


def test_moss_control_patchers_reference_bias_peft_and_controlnet_family(engine, monkeypatch, tmp_path):
    """Covers MossControlLoraPatcher (concat + reference control LoRAs, try_reuse, dedup),
    ControlNet family filtering, reference attention bias, and raw PEFT .default./adapter_config.json."""
    import importlib
    import json
    import sys

    from safetensors.torch import save_file

    from backend.args import dynamic_args
    from backend.nn import dit_control_models, moss_control
    from backend.nn.moss_image import MOSSImage as MOSSModel
    from backend.operations import using_forge_operations
    from backend.patcher.unet import UnetPatcher

    lora_dir = str(Path(__file__).resolve().parents[1] / "extensions-builtin" / "sd_forge_lora")
    cn_dir = str(Path(__file__).resolve().parents[1] / "extensions-builtin" / "sd_forge_controlnet")
    for d in (lora_dir, cn_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    networks = importlib.import_module("networks")
    from lib_controlnet import global_state
    from lib_controlnet import moss_control as cn_moss_control

    # 1. Raw PEFT `.default.` infix + `base_model.model.` + sibling `adapter_config.json`
    peft_dir = tmp_path / "peft_lora"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 24}), encoding="utf-8")
    peft_lora = {
        "base_model.model.layers.0.proj.qkv.lora_A.default.weight": torch.randn(8, 64),
        "base_model.model.layers.0.proj.qkv.lora_B.default.weight": torch.randn(192, 8),
    }
    networks.process_moss(peft_lora, metadata=None, filename=str(peft_dir / "adapter_model.safetensors"))
    assert "layers.0.proj.qkv.lora_A.weight" in peft_lora
    assert "layers.0.proj.qkv.lora_B.weight" in peft_lora
    assert peft_lora["layers.0.proj.qkv.alpha"].item() == pytest.approx(24.0)

    # 2. ControlNet family detection: MOSS active family + concat & reference control LoRAs
    monkeypatch.setattr(dynamic_args, "moss", True)
    monkeypatch.setattr(dynamic_args, "anima", False)
    monkeypatch.setattr(dynamic_args, "qwen21", False)
    monkeypatch.setattr(dynamic_args, "zimage", False)
    assert dit_control_models.active_control_family() == "moss"

    concat_path = tmp_path / "moss_image_color_depth_control.safetensors"
    concat_sd = {
        "video_embedder.weight": torch.randn(64, 384) * 0.01,
        "layers.0.proj.q.lora_A.weight": torch.randn(4, 64) * 0.01,
        "layers.0.proj.q.lora_B.weight": torch.randn(64, 4) * 0.01,
    }
    save_file(concat_sd, str(concat_path), metadata={"hayate_lora_format": "1", "alpha": "4"})

    canny_path = tmp_path / "moss_canny_control_lora.safetensors"
    canny_sd = {
        "diffusion_model.layers.0.proj.q.lora_A.weight": torch.randn(4, 64) * 0.01,
        "diffusion_model.layers.0.proj.q.lora_B.weight": torch.randn(64, 4) * 0.01,
    }
    save_file(canny_sd, str(canny_path), metadata={"modelspec.title": "MOSS Canny Control LoRA"})

    plain_path = tmp_path / "moss_style_plain.safetensors"
    save_file(canny_sd, str(plain_path), metadata={"modelspec.title": "Painterly Style"})

    assert global_state.control_model_family(str(concat_path)) == "moss"
    assert global_state.control_model_family(str(canny_path)) == "moss"
    assert global_state.control_model_family(str(plain_path)) == "unet"
    assert moss_control.slot_for_preprocessor("depth_anything_v2") == "depth"
    assert moss_control.slot_for_preprocessor("None") == "color"

    # 3. MossControlLoraPatcher try_build + try_reuse + LoRA deduplication across Color & Depth units
    p_color = moss_control.MossControlLoraPatcher.try_build_from_state_dict(concat_sd, str(concat_path))
    p_depth = moss_control.MossControlLoraPatcher.try_reuse(str(concat_path))
    assert isinstance(p_color, moss_control.MossControlLoraPatcher) and p_color.is_concat
    assert isinstance(p_depth, moss_control.MossControlLoraPatcher) and p_depth._shared is p_color._shared
    assert moss_control.MossControlLoraPatcher.try_build_from_state_dict(canny_sd, str(plain_path)) is None
    p_canny = moss_control.MossControlLoraPatcher.try_build_from_state_dict(canny_sd, str(canny_path))
    assert isinstance(p_canny, moss_control.MossControlLoraPatcher) and not p_canny.is_concat

    with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32):
        dit = MOSSModel(dim=64, ffn_dim=128, num_heads=4, num_layers=2, text_dim=32, latent_channels=128, fused_qkv=False).eval()
    for p in dit.parameters():
        torch.nn.init.normal_(p, std=0.1)
    dit.config = {}
    wrapper = torch.nn.Module()
    wrapper.diffusion_model = dit
    wrapper.computation_dtype = torch.float32
    wrapper.config = SimpleNamespace(huggingface_repo="OpenMOSS-Team/MOSS-Image-SFT")
    base_unet = UnetPatcher(wrapper, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    engine.forge_objects.unet = base_unet
    engine.forge_objects.vae = SimpleNamespace(
        encode=lambda img: torch.full((img.shape[0], 128, img.shape[1] // 16, img.shape[2] // 16), 0.25),
        first_stage_model=SimpleNamespace(process_in=lambda x: x * 2.0),
    )
    engine.model_config = SimpleNamespace(latent_format=SimpleNamespace(latent_channels=128))
    engine.is_inpaint = False

    load_calls = []
    orig_load = networks.load_lora_for_models

    def _spy_load(unet, clip, lora, sm, sc, **kw):
        load_calls.append(kw.get("filename"))
        return orig_load(unet, clip, lora, sm, sc, **kw)

    monkeypatch.setattr(networks, "load_lora_for_models", _spy_load)

    proc = SimpleNamespace(sd_model=engine, is_hr_pass=False)
    img = torch.rand(1, 3, 32, 32)
    p_color.process_after_running_preprocessors(proc, SimpleNamespace(preprocessor=SimpleNamespace(name="None")))
    p_color.process_before_every_sampling(proc, img, None, unit=SimpleNamespace(weight=0.9, guidance_start=0.0, guidance_end=1.0, module="None"))
    p_depth.process_after_running_preprocessors(proc, SimpleNamespace(preprocessor=SimpleNamespace(name="depth_anything_v2")))
    p_depth.process_before_every_sampling(proc, img, None, unit=SimpleNamespace(weight=0.7, guidance_start=0.1, guidance_end=0.8, module="depth_anything_v2"))

    # LoRA applied only ONCE across both units; BOTH color & depth slots populated; base_unet untouched
    assert len(load_calls) == 1
    assert engine.moss_extra_channels() == 256
    assert moss_control.CONCAT_SLOTS_KEY not in base_unet.model_options["transformer_options"]
    slots = engine.forge_objects.unet.model_options["transformer_options"][moss_control.CONCAT_SLOTS_KEY]
    assert set(slots) == {"color", "depth"} and slots["color"].strength == pytest.approx(0.9) and slots["depth"].strength == pytest.approx(0.7)

    # fit_concat_condition produces 256-ch tensor cleanly
    cond_256, takes_concat = engine.fit_concat_condition(torch.randn(1, 128, 2, 2), None)
    assert takes_concat and tuple(cond_256.shape) == (1, 256, 2, 2)

    # 4. Reference-conditioned ControlNet unit (Model: None on standard 128-ch MOSS) + attention bias
    engine.forge_objects.unet = base_unet.clone()
    assert cn_moss_control.takes_control_unit(engine)
    assert not cn_moss_control.takes_control_unit(SimpleNamespace())
    none_patcher = cn_moss_control.MossControlPatcher()
    none_patcher.process_after_running_preprocessors(proc, SimpleNamespace(preprocessor=SimpleNamespace(name="canny")))
    none_patcher.process_before_every_sampling(proc, img, None, unit=SimpleNamespace(weight=1.0, guidance_start=0.0, guidance_end=1.0, module="canny"))
    topts_unit = engine.forge_objects.unet.model_options["transformer_options"]
    assert len(topts_unit[moss_control.CONTROL_REFS_KEY]) == 1

    # Forward with strength=1.0 vs strength=3.0 (additive attention bias changes output cleanly)
    x_128 = torch.randn(1, 128, 2, 2)
    ctx = torch.randn(1, 4, 32)
    t = torch.tensor([500.0])
    assert moss_control.build_ref_attention_bias(4, 8, 8, [(4, 1.0)], device=torch.device("cpu"), dtype=torch.float32) is None
    with torch.inference_mode():
        monkeypatch.setattr(dynamic_args, "ref_latents", [])
        monkeypatch.setattr(dynamic_args, "moss_reference_method", None)
        monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)
        out_s1 = dit(x_128, t, ctx, transformer_options=topts_unit)
        topts_boost = {moss_control.CONTROL_REFS_KEY: [moss_control.ControlRefEntry(latent=topts_unit[moss_control.CONTROL_REFS_KEY][0].latent, strength=3.0)]}
        out_s3 = dit(x_128, t, ctx, transformer_options=topts_boost)
        assert torch.isfinite(out_s1).all() and torch.isfinite(out_s3).all()
        assert not torch.allclose(out_s1, out_s3, atol=1e-6)

    # Non-MOSS hires skip vs non-MOSS error + edge-case coverage on moss_control helpers
    non_moss_hr = SimpleNamespace(sd_model=SimpleNamespace(is_moss_engine=False), is_hr_pass=True)
    assert moss_control.attach_moss_control_unit(non_moss_hr, img, strength=1.0) == "disabled"
    assert moss_control.attach_moss_control_unit(proc, img, strength=0.0) == "disabled"
    with pytest.raises(ValueError, match="needs an image tensor"):
        moss_control.attach_moss_control_unit(proc, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires an active MOSS-Image checkpoint"):
        moss_control.attach_moss_control_unit(SimpleNamespace(sd_model=SimpleNamespace(is_moss_engine=False), is_hr_pass=False), img)

    assert not moss_control.is_moss_reference_control_lora([])
    assert not moss_control.is_moss_reference_control_lora(list(concat_sd.keys()), {"hayate_lora_format": "1"})
    assert not moss_control.is_moss_reference_control_lora([*canny_sd.keys(), "shared_block_modulation.weight"], {}, "canny.safetensors")
    assert not moss_control.is_moss_reference_control_lora([*canny_sd.keys(), "layers.0.proj.q.weird"], {}, "canny.safetensors")
    assert moss_control._patch_input_width(("set", (torch.zeros(64, 384),))) == 384
    assert moss_control._patch_input_width(("diff", (torch.zeros(64, 384), {"pad_weight": True}))) == 384
    assert moss_control._patch_input_width("other") == 0
    assert moss_control.active_control_refs(None) == []
    assert moss_control.current_step_percent() >= 0.0
    assert moss_control.MossControlLoraPatcher.try_reuse(None) is None
    assert p_color.process_before_conditioning(proc) is False
    assert p_color.process_after_every_sampling() is None
    p_color.process_before_every_sampling(non_moss_hr, img, None, unit=SimpleNamespace(weight=1.0, guidance_start=0.0, guidance_end=1.0, module="None"))
    p_color.process_before_every_sampling(proc, img, None, unit=SimpleNamespace(weight=0.0, guidance_start=0.0, guidance_end=1.0, module="None"))
    with pytest.raises(ValueError, match="requires an active MOSS-Image checkpoint"):
        p_color.process_before_every_sampling(SimpleNamespace(sd_model=SimpleNamespace(is_moss_engine=False), is_hr_pass=False), img, None, unit=SimpleNamespace(weight=1.0, guidance_start=0.0, guidance_end=1.0, module="None"))
    # Padded/truncated latent channel normalization in assemble_concat_condition
    pad_slot = {"color": moss_control.ConcatSlot(latent=torch.ones(1, 64, 2, 2)), "depth": moss_control.ConcatSlot(latent=torch.ones(1, 160, 2, 2))}
    c_norm, def_norm = moss_control.assemble_concat_condition(pad_slot, torch.zeros(1, 128, 2, 2))
    assert not def_norm and c_norm.shape == (1, 256, 2, 2)


def test_moss_edit_hq_v5_charref_vision_only_kv_cache_strength_and_negative_vision(engine, monkeypatch):
    """Covers Edit-HQ v5 (512px vision), CharRef Vision Only (skips VAE latents),
    moss_kv_cache toggle, moss_ref_strength propagation, and moss_negative_vision."""
    from backend.args import dynamic_args
    from backend.diffusion_engine import moss_image
    from modules import shared as mod_shared

    monkeypatch.setattr(mod_shared, "opts", SimpleNamespace(reference_max_side=1024))

    # 1. Edit-HQ v5: 512px vision resize + kv_cache=False + ref_strength=1.5 + negative vision
    monkeypatch.setattr(
        moss_image,
        "opts",
        SimpleNamespace(
            moss_do_reference="ai-toolkit",
            moss_vision_size=512,
            moss_kv_cache=False,
            moss_ref_strength=1.5,
            moss_negative_vision=True,
        ),
    )
    engine.ref_latents = ["r1"]
    engine.get_learned_conditioning(_prompt("turn the jacket emerald green"))
    assert dynamic_args.moss_reference_method == "index_timestep_zero_isolated"
    assert dynamic_args.moss_kv_cache is False
    assert dynamic_args.moss_ref_strength == pytest.approx(1.5)
    assert engine.text_processing_engine_qwen.calls[-1] == (["turn the jacket emerald green"], [("vision", "r1")])

    # Negative prompt receives the same vision images when moss_negative_vision=True
    engine.get_learned_conditioning(_prompt("blurry", negative=True))
    assert engine.text_processing_engine_qwen.calls[-1] == (["blurry"], [("vision", "r1")])

    # Real encode_vision respects moss_vision_size=512 vs 384
    raw_img = torch.rand(1, 1024, 1024, 3)
    real_encode = moss_image.MOSSImage.encode_vision.__get__(engine, moss_image.MOSSImage)
    engine.forge_objects.vae = SimpleNamespace(
        encode=lambda x: torch.zeros(1, 128, 4, 4),
        first_stage_model=SimpleNamespace(process_in=lambda x: x),
    )
    engine.model_config = SimpleNamespace(latent_format=SimpleNamespace(latent_channels=128))
    v512, _ = real_encode(raw_img)
    assert max(v512.shape[1], v512.shape[2]) > 440  # ~512x512 vs 384x384

    # 2. CharRef Vision Only: encodes vision WITHOUT touching VAE or injecting ref_latents
    vae_called = []
    engine.forge_objects.vae = SimpleNamespace(
        encode=lambda x: (vae_called.append(True), torch.zeros(1, 128, 4, 4))[1],
        first_stage_model=SimpleNamespace(process_in=lambda x: x),
    )
    monkeypatch.setattr(
        moss_image,
        "opts",
        SimpleNamespace(
            moss_do_reference="Vision Only",
            moss_vision_size=512,
            moss_kv_cache=True,
            moss_ref_strength=1.0,
            moss_negative_vision=False,
        ),
    )
    engine.ref_latents = [raw_img]
    engine.get_learned_conditioning(_prompt("same character riding a bicycle in Paris"))
    assert vae_called == []
    assert dynamic_args.ref_latents == []
    assert dynamic_args.moss_reference_method is None
    assert len(engine.text_processing_engine_qwen.calls[-1][1]) == 1

    # Negative prompt does NOT receive vision when moss_negative_vision=False
    engine.get_learned_conditioning(_prompt("bad anatomy", negative=True))
    assert engine.text_processing_engine_qwen.calls[-1] == (["bad anatomy"], [])

    # clear_references resets everything cleanly
    engine.clear_references()
    assert dynamic_args.moss_kv_cache is True and dynamic_args.moss_ref_strength == pytest.approx(1.0)
    assert engine._last_vision_images == []


def test_moss_layout_json_comments_hex_palette_and_pup_layout_mode(monkeypatch):
    """1. comments.strip_comments must preserve #HEX palette codes & URLs inside MOSS Layout JSON
    prompts while still stripping # / // / /* */ comments on trailing extra lines & plain prompts.
    2. Prompt Upsampler (PUP) supports official MOSS Layout JSON mode on family='moss', mode='t2i_bbox'."""
    import json

    from modules import shared as mod_shared
    from modules.processing_scripts import comments
    from remi.prompt_tools import pup

    monkeypatch.setattr(mod_shared, "opts", SimpleNamespace(enable_prompt_comments=True))

    layout_json = json.dumps(
        {
            "summary": {"caption": "Neon street poster", "palette": ["#1E293B", "#F59E0B"], "canvas": "single"},
            "items": [{"label": "text", "caption": "url banner", "text": "https://moss.cn", "bbox": [-100, -200, 100, 200], "palette": ["#FF00AA"]}],
            "bbox_coord_space": "abs_centralized",
            "bbox_format": "yxyx",
        }
    )
    # Leading JSON object preserves #HEX and https:// verbatim
    assert comments.strip_comments(layout_json) == layout_json
    # Trailing comment after closing brace is stripped cleanly while JSON + LoRA stay intact
    with_lora_and_comment = f"{layout_json}\n<lora:moss_turbo:1> # fast 8-step\n/* block note */"
    cleaned = comments.strip_comments(with_lora_and_comment)
    assert cleaned.startswith(layout_json) and "<lora:moss_turbo:1>" in cleaned and "fast 8-step" not in cleaned and "block note" not in cleaned
    # Plain prompts retain standard comment stripping
    assert comments.strip_comments("a red fox # remove me\nnext // gone") == "a red fox\nnext"

    # PUP MOSS Layout JSON system prompt + post-processing (paren escaping + layout_rows extraction)
    sys_prompt = pup.get_pup_system_prompt("moss", "t2i_bbox")
    assert "abs_centralized" in sys_prompt and "yxyx" in sys_prompt and "palette" in sys_prompt
    assert pup.get_pup_system_prompt("moss", "t2i") == pup.MOSS_T2I_PROMPT
    assert pup.get_pup_system_prompt("moss", "i2i") == pup.MOSS_I2I_PROMPT

    raw_vlm_json = json.dumps(
        {
            "summary": {"caption": "Studio shot (warm)", "palette": ["#1E293B"]},
            "items": [{"label": "object", "caption": "ceramic mug (matte)", "bbox": [-120, -120, 120, 120]}],
            "bbox_coord_space": "abs_centralized",
            "bbox_format": "yxyx",
        }
    )
    warnings: list = []
    out_prompt, rows, vgl = pup._postprocess_pup_output(raw_vlm_json, "t2i_bbox", "moss", None, warnings)
    assert warnings == [] and vgl is None and rows is not None and len(rows) == 1
    assert r"\(warm\)" in out_prompt and r"\(matte\)" in out_prompt and "#1E293B" in out_prompt

    bad_warnings: list = []
    bad_out, bad_rows, _ = pup._postprocess_pup_output("not json", "t2i_bbox", "moss", None, bad_warnings)
    assert bad_out == "not json" and bad_rows is None and len(bad_warnings) == 1


def test_moss_workflow_advice_covers_2_3_4_8_step_opd_edit_hq_v5_charref_small_encoder_and_control():
    from backend.nn.dit_advice import _evaluate_moss_advice

    # 2-step IDM & 3-step Mini-Turbo recommend exact step counts
    idm = {a.code: a for a in _evaluate_moss_advice(ckpt_name="MOSS-Image-IDM-2-Steps.safetensors", lora_names=[], steps=50, cfg=3.0, has_refs=False, opts=SimpleNamespace())}
    assert idm["moss.dmd_turbo_mismatch"].patch == {"sampler.steps": {"value": 2}, "cfg_scale": {"value": 1.0}}

    mini = {a.code: a for a in _evaluate_moss_advice(ckpt_name="MOSS-Image-SFT.safetensors", lora_names=["moss-sft-mini-turbo"], steps=30, cfg=3.0, has_refs=False, opts=SimpleNamespace())}
    assert mini["moss.dmd_turbo_mismatch"].patch == {"sampler.steps": {"value": 3}, "cfg_scale": {"value": 1.0}}

    # OPD-primed checkpoint advice
    opd = {a.code: a for a in _evaluate_moss_advice(ckpt_name="Kromoss-v3-OPD-primed.safetensors", lora_names=[], steps=50, cfg=3.0, has_refs=False, opts=SimpleNamespace())}
    assert opd["moss.opd_primed_recipe"].patch == {"sampler.steps": {"value": 28}, "cfg_scale": {"value": 3.0}}

    # Edit-HQ v5 recommends Vision Size 512 + ai-toolkit
    v5 = {
        a.code: a
        for a in _evaluate_moss_advice(
            ckpt_name="MOSS-Image-SFT.safetensors",
            lora_names=["MOSS-Image-Edit-HQ-v5"],
            steps=28,
            cfg=3.0,
            has_refs=True,
            opts=SimpleNamespace(moss_do_reference="ai-toolkit", moss_vision_size=384),
        )
    }
    assert v5["moss.edit_hq_v5_vision_size"].patch == {"__options__": {"moss_vision_size": 512}}

    # CharRef recommends Vision Only
    charref = {
        a.code: a
        for a in _evaluate_moss_advice(
            ckpt_name="MOSS-Image-SFT.safetensors",
            lora_names=["MOSS-Image-CharRef"],
            steps=28,
            cfg=3.0,
            has_refs=True,
            opts=SimpleNamespace(moss_do_reference="Disable"),
        )
    }
    assert charref["moss.ref_disabled"].patch == {"__options__": {"moss_do_reference": "Vision Only"}}

    # Smaller Qwen3.5 encoder + ai-toolkit / Vision Only triggers proactive conflict warning
    small_enc = {
        a.code: a
        for a in _evaluate_moss_advice(
            ckpt_name="MOSS-Image-SFT.safetensors",
            lora_names=[],
            steps=28,
            cfg=3.0,
            has_refs=True,
            opts=SimpleNamespace(moss_do_reference="ai-toolkit", forge_additional_modules=["qwen3.5-4b-bf16.safetensors", "moss-4b-encoder-adapter.safetensors"]),
        )
    }
    assert small_enc["moss.small_encoder_vision_conflict"].patch == {"__options__": {"moss_do_reference": "Moss-Image-Edit"}}

    # Color/Depth concat control LoRA gives ControlNet slot guidance
    cd = {
        a.code: a
        for a in _evaluate_moss_advice(
            ckpt_name="MOSS-Image-SFT.safetensors",
            lora_names=["moss_image_color_depth_control"],
            steps=28,
            cfg=3.0,
            has_refs=False,
            opts=SimpleNamespace(),
        )
    }
    assert "moss.color_depth_control_hint" in cd


def test_dit_cache_tensor_version_handles_quantized_inference_tensors():
    """Regression from real L4 GPU run on moss_image_sft_int8_convrot.safetensors:
    QuantizedTensor subclasses wrapping inference _qdata report is_inference() == False
    on the outer wrapper yet raise RuntimeError on ._version access, and have data_ptr() == 0."""
    from backend.nn._cache import _data_ptr, module_state_token, tensor_token, tensor_version
    from backend.quant_ops import QuantizedTensor

    with torch.inference_mode():
        raw = torch.randn(32, 32, dtype=torch.bfloat16)
        qt = QuantizedTensor.from_float(raw, "TensorWiseINT8Layout")
        mod = torch.nn.Module()
        mod.weight = torch.nn.Parameter(qt, requires_grad=False)

    assert tensor_version(qt) == -1
    assert _data_ptr(qt) == qt._qdata.data_ptr() and _data_ptr(qt) != 0
    tok = tensor_token(qt)
    assert tok[1] == qt._qdata.data_ptr() and tok[2] == -1

    params_tok, hooks_tok = module_state_token(mod)
    assert len(params_tok) == 1 and params_tok[0][1] == qt._qdata.data_ptr() and params_tok[0][2] == -1
    assert hooks_tok == ()

    # Explicitly exercise RuntimeError fallback on non-inference wrapper over inference storage
    class _FakeInferenceProxy:
        def is_inference(self):
            return False

        @property
        def _version(self):
            raise RuntimeError("Inference tensors do not track version counter.")

    assert tensor_version(_FakeInferenceProxy()) == -1  # type: ignore[arg-type]


def test_moss_audit_hardening_ref_strength_zero_masked_sdpa_gguf_set_weight_cache_and_comments(monkeypatch):
    """Pins all independent audit hardening fixes:
    1. moss_ref_strength=0.0 applies suppression bias (not silently coerced to 1.0) and routes
       masked attention directly through attention_pytorch (avoiding Flash/Sage mask failures).
    2. SetWeightAdapter preserves float dtype when patching non-float GGUF/uint8 weights.
    3. _reference_inference_memory skips MOSS KV reserve when moss_kv_cache=False and counts moss_control_refs.
    4. comments.strip_comments still strips comments on unclosed leading '{' wildcard prompts."""
    from backend.args import dynamic_args
    from backend.nn import moss_control
    from backend.nn import moss_image as moss_nn
    from backend.operations import using_forge_operations
    from backend.sampling.sampling_function import _reference_inference_memory
    from modules import shared as mod_shared
    from modules.processing_scripts import comments
    from modules_forge.packages.comfy.lora import SetWeightAdapter

    # 1. moss_ref_strength=0.0 routes through attention_pytorch with non-None mask (not coerced to 1.0)
    with using_forge_operations(device=torch.device("cpu"), dtype=torch.float32):
        dit = moss_nn.MOSSImage(dim=64, ffn_dim=128, num_heads=4, num_layers=1, text_dim=32, latent_channels=128).eval()
    for p in dit.parameters():
        torch.nn.init.normal_(p, std=0.05)

    attn_calls: list[tuple[str, bool]] = []
    orig_pt = moss_nn.attention_pytorch
    orig_fn = moss_nn.attention_function

    def _spy_pt(q, k, v, heads, mask=None, **kw):
        attn_calls.append(("pytorch", mask is not None))
        return orig_pt(q, k, v, heads, mask=mask, **kw)

    def _spy_fn(q, k, v, heads, **kw):
        attn_calls.append(("function", kw.get("mask") is not None))
        return orig_fn(q, k, v, heads, **kw)

    monkeypatch.setattr(moss_nn, "attention_pytorch", _spy_pt)
    monkeypatch.setattr(moss_nn, "attention_function", _spy_fn)
    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.randn(1, 128, 2, 2)])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index_timestep_zero_isolated")
    monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)
    monkeypatch.setattr(dynamic_args, "moss_kv_cache", True)
    monkeypatch.setattr(dynamic_args, "moss_ref_strength", 0.0)

    with torch.inference_mode():
        out_zero = dit(torch.randn(1, 128, 2, 2), torch.tensor([500.0]), torch.randn(1, 3, 32))
    assert torch.isfinite(out_zero).all()
    assert ("pytorch", True) in attn_calls

    attn_calls.clear()
    monkeypatch.setattr(dynamic_args, "moss_ref_strength", 1.0)
    with torch.inference_mode():
        dit(torch.randn(1, 128, 2, 2), torch.tensor([500.0]), torch.randn(1, 3, 32))
    assert all(kind == "function" for kind, _ in attn_calls)

    # 2. SetWeightAdapter preserves float dtype over uint8 / GGUF-backed weights
    target_bf16 = torch.randn(16, 384, dtype=torch.bfloat16)
    adapter = SetWeightAdapter(target_bf16)
    out_w = adapter.calculate_weight(torch.zeros(16, 128, dtype=torch.uint8), "k", 1.0, 1.0, None, lambda x: x)
    assert out_w.dtype == torch.bfloat16 and tuple(out_w.shape) == (16, 384)

    # 3. _reference_inference_memory respects moss_kv_cache=False and counts moss_control_refs
    unet_stub = SimpleNamespace(
        model=SimpleNamespace(computation_dtype=torch.bfloat16, diffusion_model=dit),
        model_options={"transformer_options": {moss_control.CONTROL_REFS_KEY: [moss_control.ControlRefEntry(latent=torch.zeros(1, 128, 2, 2), strength=1.0)]}},
    )
    monkeypatch.setattr(dynamic_args, "moss", True)
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", None)
    monkeypatch.setattr(dynamic_args, "moss_kv_cache", True)
    assert _reference_inference_memory(unet_stub, [1, 128, 2, 2]) > 0
    monkeypatch.setattr(dynamic_args, "moss_kv_cache", False)
    assert _reference_inference_memory(unet_stub, [1, 128, 2, 2]) == 0

    # 4. comments.strip_comments strips comments on unclosed leading '{' wildcard prompts
    monkeypatch.setattr(mod_shared, "opts", SimpleNamespace(enable_prompt_comments=True))
    assert comments.strip_comments("{red|blue # remove this") == "{red|blue"


# region Conditioning scope — references are prepared once per setup_conds (the negative
# encodes first, a one-sided prompt-cache hit still gets the same reference latents)


@pytest.fixture
def scoped_engine(engine, webui, monkeypatch):
    """The ``engine`` installed as ``shared.sd_model`` so the real
    ``StableDiffusionProcessing.setup_conds`` / ``Txt2Img.calculate_hr_conds`` and the real
    prompt_parser drive it; only the text engine and the VAE encode are stubs."""
    from backend.args import dynamic_args
    from backend.diffusion_engine import moss_image
    from modules import shared
    from modules.processing import StableDiffusionProcessing, StableDiffusionProcessingTxt2Img

    monkeypatch.setattr(moss_image, "opts", webui.opts)
    monkeypatch.setattr(shared, "sd_model", engine)
    monkeypatch.setattr(dynamic_args, "moss", True)
    monkeypatch.setattr(dynamic_args, "last_extra_generation_params", {})
    for owner, name in (
        (StableDiffusionProcessing, "cached_c"),
        (StableDiffusionProcessing, "cached_uc"),
        (StableDiffusionProcessingTxt2Img, "cached_hr_c"),
        (StableDiffusionProcessingTxt2Img, "cached_hr_uc"),
    ):
        monkeypatch.setattr(owner, name, [None, None, None])
    engine.extra_generation_params = {}
    engine.encoded = []
    encode = engine.encode_vision

    def tracking(image):
        engine.encoded.append(image)
        return encode(image)

    engine.encode_vision = tracking
    monkeypatch.setitem(webui.opts.data, "moss_do_reference", "ai-toolkit")
    monkeypatch.setitem(webui.opts.data, "moss_negative_vision", False)
    return engine


def _p(prompt="a cat", negative="bad", cfg=7.0, sampler="Euler", keep_negative=False):
    from modules.processing import StableDiffusionProcessing

    p = StableDiffusionProcessing(prompt=prompt, negative_prompt=negative, sampler_name=sampler, steps=4, cfg_scale=cfg, width=64, height=64)
    p.prompts = [prompt]
    p.negative_prompts = [negative]
    p.extra_network_data = {}
    if keep_negative:
        p.keep_negative_conds = True
    return p


def test_conditioning_scope_prepares_once_before_the_first_negative_encode(scoped_engine, webui, monkeypatch):
    """``setup_conds`` encodes the negative before the positive: the scope consumes the
    references once and VAE-prepares them first, so the negative (with the vision-to-negative
    option) and the positive see them and the encode is not repeated per prompt."""

    from backend.args import dynamic_args

    monkeypatch.setitem(webui.opts.data, "moss_negative_vision", True)
    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]

    _p().setup_conds()

    assert scoped_engine.text_processing_engine_qwen.calls == [(["bad"], [("vision", a)]), (["a cat"], [("vision", a)])]
    assert dynamic_args.ref_latents == [("latent", a)] and dynamic_args.moss_reference_method == "index_timestep_zero_isolated"
    assert scoped_engine.encoded == [a]


def test_conditioning_scope_changed_or_removed_references_reprepare(scoped_engine, webui, monkeypatch):
    from backend.args import dynamic_args

    monkeypatch.setitem(webui.opts.data, "moss_negative_vision", True)
    a, b = torch.zeros(1, 3, 8, 8), torch.ones(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    _p().setup_conds()
    assert dynamic_args.ref_latents == [("latent", a)]
    assert scoped_engine.text_processing_engine_qwen.calls[-2:] == [(["bad"], [("vision", a)]), (["a cat"], [("vision", a)])]

    scoped_engine.ref_latents = [b]
    _p().setup_conds()
    assert dynamic_args.ref_latents == [("latent", b)]
    assert scoped_engine.text_processing_engine_qwen.calls[-2:] == [(["bad"], [("vision", b)]), (["a cat"], [("vision", b)])]
    assert scoped_engine.encoded == [a, b]

    scoped_engine.ref_latents = []  # removed without clear_references: the next scope resets the prepared state
    _p().setup_conds()
    assert dynamic_args.ref_latents == [] and dynamic_args.moss_reference_method is None
    assert scoped_engine.text_processing_engine_qwen.calls[-2:] == [(["bad"], []), (["a cat"], [])]

    scoped_engine.ref_latents = [b]
    _p().setup_conds()
    assert dynamic_args.ref_latents == [("latent", b)]

    scoped_engine.clear_references()
    _p().setup_conds()
    assert dynamic_args.ref_latents == [] and dynamic_args.moss_reference_method is None
    assert scoped_engine.text_processing_engine_qwen.calls[-2:] == [(["bad"], []), (["a cat"], [])]
    assert scoped_engine.encoded == [a, b, b]


def test_conditioning_scope_disabling_and_reenabling_reprepares(scoped_engine, webui, monkeypatch):
    from backend.args import dynamic_args

    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    _p().setup_conds()

    monkeypatch.setitem(webui.opts.data, "moss_do_reference", "Disable")
    _p().setup_conds()
    assert dynamic_args.ref_latents == [] and dynamic_args.moss_reference_method is None
    assert scoped_engine.text_processing_engine_qwen.calls[-2:] == [(["bad"], []), (["a cat"], [])]

    monkeypatch.setitem(webui.opts.data, "moss_do_reference", "ai-toolkit")
    _p().setup_conds()
    assert dynamic_args.ref_latents == [("latent", a)]
    assert scoped_engine.encoded == [a, a]


def test_conditioning_scope_toggling_negative_vision_reencodes_the_same_prompt(scoped_engine, webui, monkeypatch):
    """``moss_negative_vision`` is part of the conditioning cache key: the same negative
    re-encodes against (or without) the prepared references when the flag flips."""

    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]

    monkeypatch.setitem(webui.opts.data, "moss_negative_vision", True)
    _p().setup_conds()
    assert scoped_engine.text_processing_engine_qwen.calls[-2:] == [(["bad"], [("vision", a)]), (["a cat"], [("vision", a)])]

    monkeypatch.setitem(webui.opts.data, "moss_negative_vision", False)
    _p().setup_conds()
    assert scoped_engine.text_processing_engine_qwen.calls[-2:] == [(["bad"], []), (["a cat"], [("vision", a)])]

    monkeypatch.setitem(webui.opts.data, "moss_negative_vision", True)
    _p().setup_conds()
    assert scoped_engine.text_processing_engine_qwen.calls[-2:] == [(["bad"], [("vision", a)]), (["a cat"], [("vision", a)])]
    assert scoped_engine.encoded == [a]  # the references prepared once served every flip


def test_conditioning_scope_ini_latent_restored_per_batch_reuses_the_preparation(scoped_engine):
    """img2img/edit: ``process_images_inner`` restores ``ini_latent`` before each batch's
    ``setup_conds`` — every scope consumes it, and the same content key reuses the prepared
    ref latents without another VAE encode."""

    from backend.args import dynamic_args

    ini, stitched = torch.zeros(1, 3, 8, 8), torch.ones(1, 3, 8, 8)
    scoped_engine.ini_latent = ini
    scoped_engine.ref_latents = [stitched]
    _p().setup_conds()
    assert scoped_engine.ini_latent is None
    assert dynamic_args.ref_latents == [("latent", ini), ("latent", stitched)]
    assert scoped_engine.encoded == [ini, stitched]

    scoped_engine.ini_latent = ini  # the per-batch restoration for the next iteration's prompts
    _p(prompt="a dog").setup_conds()
    assert scoped_engine.ini_latent is None
    assert dynamic_args.ref_latents == [("latent", ini), ("latent", stitched)]
    assert scoped_engine.encoded == [ini, stitched]
    assert scoped_engine.text_processing_engine_qwen.calls[-1] == (["a dog"], [("vision", ini), ("vision", stitched)])


def test_conditioning_scope_cfg1_skips_the_negative_but_keeps_the_references(scoped_engine):
    from backend.args import dynamic_args

    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    _p(cfg=1.0).setup_conds()
    assert scoped_engine.text_processing_engine_qwen.calls == [(["a cat"], [("vision", a)])]
    assert dynamic_args.ref_latents == [("latent", a)]


@pytest.mark.parametrize("kw", [{"keep_negative": True}, {"sampler": "Euler CFG++"}], ids=["keep_negative_conds", "cfg_pp"])
def test_conditioning_scope_cfg1_with_an_unconditional_pass_still_encodes_it(scoped_engine, webui, kw, monkeypatch):
    """keep_negative_conds (a script reading uc) and CFG++ (its noise direction comes from the
    unconditional pass) both encode the negative at CFG 1 — with the references."""

    monkeypatch.setitem(webui.opts.data, "moss_negative_vision", True)
    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    _p(cfg=1.0, **kw).setup_conds()
    assert scoped_engine.text_processing_engine_qwen.calls == [(["bad"], [("vision", a)]), (["a cat"], [("vision", a)])]


def test_conditioning_scope_distinct_prompts_encode_in_one_call(scoped_engine):
    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    p = _p()
    p.prompts = ["a cat", "a dog"]
    p.setup_conds()
    assert scoped_engine.text_processing_engine_qwen.calls == [(["bad"], []), (["a cat"], [("vision", a)]), (["a dog"], [("vision", a)])]
    assert scoped_engine.encoded == [a]


def test_conditioning_scope_prompt_cache_hits_keep_the_prepared_references(scoped_engine, webui, monkeypatch):
    """A repeated generation with the same references hits the cond caches without re-encoding
    anything; a one-sided hit still runs the other prompt against the same VAE refs."""

    from backend.args import dynamic_args

    monkeypatch.setitem(webui.opts.data, "moss_negative_vision", True)
    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    _p().setup_conds()
    assert len(scoped_engine.text_processing_engine_qwen.calls) == 2

    _p().setup_conds()  # same refs and prompts: a full hit — nothing encodes again
    assert len(scoped_engine.text_processing_engine_qwen.calls) == 2
    assert scoped_engine.encoded == [a]
    assert dynamic_args.ref_latents == [("latent", a)]

    _p(prompt="a dog").setup_conds()  # the negative hits, the positive misses
    assert scoped_engine.text_processing_engine_qwen.calls[-1] == (["a dog"], [("vision", a)])
    assert len(scoped_engine.text_processing_engine_qwen.calls) == 3

    _p(prompt="a dog", negative="ugly").setup_conds()  # the positive hits, the negative misses
    assert scoped_engine.text_processing_engine_qwen.calls[-1] == (["ugly"], [("vision", a)])
    assert len(scoped_engine.text_processing_engine_qwen.calls) == 4
    assert scoped_engine.encoded == [a]


def test_conditioning_scope_hires_reuses_the_prepared_references(scoped_engine, webui, monkeypatch):
    """Hires txt2img: ``calculate_hr_conds`` is a second scope in the same run — the persistent
    ImageStitch references give the same key, so the first preparation serves both passes."""

    from modules.processing import StableDiffusionProcessingTxt2Img

    monkeypatch.setitem(webui.opts.data, "moss_negative_vision", True)
    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    p = StableDiffusionProcessingTxt2Img(prompt="a cat", negative_prompt="bad", sampler_name="Euler", steps=4, cfg_scale=7.0, width=64, height=64, enable_hr=True, hr_cfg=7.0, hr_scale=2.0)
    p.prompts, p.negative_prompts, p.extra_network_data = ["a cat"], ["bad"], {}
    p.hr_prompts, p.hr_negative_prompts, p.hr_extra_network_data = ["a cat HR"], ["bad HR"], {}
    p.hr_upscale_to_x = p.hr_upscale_to_y = 128

    p.setup_conds()

    assert scoped_engine.text_processing_engine_qwen.calls == [
        (["bad"], [("vision", a)]),
        (["a cat"], [("vision", a)]),
        (["bad HR"], [("vision", a)]),
        (["a cat HR"], [("vision", a)]),
    ]
    assert scoped_engine.encoded == [a]


def test_conditioning_scope_a_failed_prepare_keeps_the_sources_and_recovers(scoped_engine):
    """A VAE failure inside the scope drops the prepared dynamic state but not the still-pending
    source references (ImageStitch must not read them as consumed) — the next setup works."""

    from backend.args import dynamic_args

    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    encode = scoped_engine.encode_vision
    scoped_engine.encode_vision = lambda image: (_ for _ in ()).throw(RuntimeError("VAE blew up"))

    with pytest.raises(RuntimeError):
        _p().setup_conds()

    assert dynamic_args.ref_latents == [] and scoped_engine._prepared_key is None
    assert scoped_engine.ref_latents == [a]
    assert scoped_engine._in_conditioning is False

    scoped_engine.encode_vision = encode
    _p().setup_conds()
    assert dynamic_args.ref_latents == [("latent", a)]
    assert scoped_engine.encoded == [a]


def test_conditioning_scope_an_encoder_error_resets_and_recovers(scoped_engine):
    """An exception inside the text encoder (not the prepare) still drops the prepared dynamic
    state while the source references stay pending, and the next setup re-prepares them."""

    from backend.args import dynamic_args

    a = torch.zeros(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    encoder = scoped_engine.text_processing_engine_qwen
    scoped_engine.text_processing_engine_qwen = lambda prompt, images=None: (_ for _ in ()).throw(RuntimeError("encoder blew up"))

    with pytest.raises(RuntimeError):
        _p().setup_conds()

    assert dynamic_args.ref_latents == [] and dynamic_args.moss_reference_method is None
    assert scoped_engine._prepared_key is None and scoped_engine._in_conditioning is False
    assert scoped_engine.ref_latents == [a]

    scoped_engine.text_processing_engine_qwen = encoder
    _p().setup_conds()
    assert dynamic_args.ref_latents == [("latent", a)]
    assert scoped_engine.encoded == [a, a]  # VAE-prepared again after the reset


def test_conditioning_scope_a_direct_positive_invalidates_the_prepared_key(scoped_engine):
    """A conditioning call outside a scope (a caller not going through setup_conds) prepares as
    before — the next scope does not mistake it for its own tracked preparation."""

    from backend.args import dynamic_args

    a, b = torch.zeros(1, 3, 8, 8), torch.ones(1, 3, 8, 8)
    scoped_engine.ref_latents = [a]
    scoped_engine.get_learned_conditioning(_prompt("a cat"))
    assert dynamic_args.ref_latents == [("latent", a)]

    scoped_engine.ref_latents = [b]
    _p().setup_conds()
    assert dynamic_args.ref_latents == [("latent", b)]
    assert scoped_engine.encoded == [a, b]


def test_conditioning_scope_is_absent_for_other_engines(webui, monkeypatch):
    """An engine without ``conditioning_scope`` runs the old negative-then-positive order
    unchanged, and the reference key stays None."""

    from modules import shared

    calls = []

    class _PlainModel:
        extra_generation_params: dict = {}

        def set_clip_skip(self, clip_skip):
            pass

        def get_learned_conditioning(self, prompt):
            calls.append((list(prompt), bool(prompt.is_negative_prompt)))
            return ["cond" for _ in prompt]

    monkeypatch.setattr(shared, "sd_model", _PlainModel())
    p = _p()
    p.setup_conds()
    assert calls == [(["bad"], True), (["a cat"], False)]
    assert p._conditioning_reference_key is None


# endregion


# region Compact reference attention — the (1,1,1,K) key bias + split rows replace
# the dense (Q,K) mask; the dense builder stays as the override-hook fallback


def _rand_qkv(batch, q_len, k_len, heads, head_dim, dtype):
    gen = torch.Generator().manual_seed(11)
    return (
        torch.randn(batch, q_len, heads * head_dim, generator=gen, dtype=dtype),
        torch.randn(batch, k_len, heads * head_dim, generator=gen, dtype=dtype),
        torch.randn(batch, k_len, heads * head_dim, generator=gen, dtype=dtype),
    )


@pytest.mark.parametrize("kv", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("strengths", [(0.0,), (0.25,), (1.5,), (1.0, 0.5), (1.0, 1.0)])
@pytest.mark.parametrize("batch", [1, 2])
def test_reference_attention_matches_the_dense_mask(batch, strengths, dtype, kv):
    """Split-row attention with the compact ``(1,1,1,K)`` bias equals one SDPA call
    with the dense ``(1,1,Q,K)`` mask, for KV-cached (no ref rows in q) and joint
    (ref rows in q and k) layouts and every strength shape — and the text/ref rows
    are identical to an unmasked call's."""

    from backend.nn import moss_control
    from backend.nn import moss_image as moss_nn

    video_len, text_len = 9, 4
    ref_lens = (3, 2)[: len(strengths)]
    refs = list(zip(ref_lens, strengths, strict=True))
    base = video_len + text_len
    q_len = base + (0 if kv else sum(ref_lens))
    k_len = base + sum(ref_lens)
    q, k, v = _rand_qkv(batch, q_len, k_len, 2, 8, dtype)
    compact = moss_control.reference_key_bias(base, refs, device=q.device, dtype=dtype)
    dense = moss_control.build_ref_attention_bias(video_len, q_len, base, refs, device=q.device, dtype=dtype)
    assert (compact is None) == (dense is None)
    if compact is not None:
        assert compact.shape == (1, 1, 1, k_len) and dense.shape == (1, 1, q_len, k_len)
    actual = moss_nn.reference_attention(q, k, v, 2, video_len, compact, {})
    expected = moss_nn.attention_pytorch(q, k, v, 2, mask=dense, transformer_options={})
    torch.testing.assert_close(actual, expected)
    unmasked = moss_nn.attention_pytorch(q, k, v, 2, mask=None, transformer_options={})
    if video_len < q_len:
        torch.testing.assert_close(actual[:, video_len:], unmasked[:, video_len:])


@pytest.mark.parametrize("kv", [True, False])
def test_tiled_reference_attention_is_one_call_over_views(monkeypatch, kv):
    """``_tiled_reference_attention`` folds the aligned query rows into a fake
    batch of 128-row tiles and makes ONE ``attention_pytorch`` call over views
    (no copies): q is reshaped in place, K/V are expanded with stride(0)==0, and
    the tile mask carries the compact bias on video tiles and zeros elsewhere —
    numerically identical to one dense-mask SDPA call."""

    from backend.nn import moss_control
    from backend.nn import moss_image as moss_nn

    video_len, text_len = 256, 128
    refs = [(128, 0.25), (128, 0.0)]
    base = video_len + text_len
    ref_tokens = sum(n for n, _ in refs)
    q_len = base + (0 if kv else ref_tokens)
    k_len = base + ref_tokens
    q, k, v = _rand_qkv(1, q_len, k_len, 2, 8, torch.float32)
    compact = moss_control.reference_key_bias(base, refs, device=q.device, dtype=q.dtype)
    dense = moss_control.build_ref_attention_bias(video_len, q_len, base, refs, device=q.device, dtype=q.dtype)
    assert compact.shape == (1, 1, 1, k_len)

    calls = []
    real = moss_nn.attention_pytorch

    def spy(q2, k2, v2, heads, mask=None, **kw):
        calls.append((q2, k2, v2, mask))
        return real(q2, k2, v2, heads, mask=mask, **kw)

    monkeypatch.setattr(moss_nn, "attention_pytorch", spy)
    actual = moss_nn._tiled_reference_attention(q, k, v, 2, video_len, compact, {})

    assert len(calls) == 1
    q2, k2, v2, mask = calls[0]
    for source, view in ((q, q2), (k, k2), (v, v2)):
        assert view.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
    assert k2.stride(0) == 0 and v2.stride(0) == 0
    assert mask.shape == (q_len // 128, 1, 1, k_len)
    video_tiles = video_len // 128
    torch.testing.assert_close(mask[:video_tiles], compact.expand(video_tiles, 1, 1, k_len))
    assert (mask[video_tiles:] == 0).all()

    expected = moss_nn.attention_pytorch(q, k, v, 2, mask=dense, transformer_options={})
    torch.testing.assert_close(actual, expected)


def test_reference_attention_edge_row_splits():
    """``video_len`` covering every query row is one masked call; zero video rows
    is one unmasked call — both equal their dense-mask counterparts."""

    from backend.nn import moss_control
    from backend.nn import moss_image as moss_nn

    q, k, v = _rand_qkv(1, 6, 11, 2, 8, torch.float64)
    bias = moss_control.reference_key_bias(6, [(5, 0.5)], device=q.device, dtype=q.dtype)
    all_masked = moss_control.build_ref_attention_bias(6, 6, 6, [(5, 0.5)], device=q.device, dtype=q.dtype)
    torch.testing.assert_close(
        moss_nn.reference_attention(q, k, v, 2, 6, bias, {}),
        moss_nn.attention_pytorch(q, k, v, 2, mask=all_masked, transformer_options={}),
    )
    none_masked = moss_control.build_ref_attention_bias(0, 6, 6, [(5, 0.5)], device=q.device, dtype=q.dtype)
    torch.testing.assert_close(
        moss_nn.reference_attention(q, k, v, 2, 0, bias, {}),
        moss_nn.attention_pytorch(q, k, v, 2, mask=none_masked, transformer_options={}),
    )


def test_reference_attention_production_forward_uses_the_compact_bias(monkeypatch):
    """The DiT forward hands attention the ``(video_len, (1,1,1,K))`` tuple: per
    layer one masked call for the video rows plus one unmasked for the rest — and
    ``optimized_attention_override`` keeps the dense ``(Q,K)`` mask contract."""

    from backend.args import dynamic_args
    from backend.nn import moss_image as moss_nn

    dit = _tiny_moss_dit(num_layers=2, dim=32, ffn_dim=64, num_heads=2, text_dim=16, latent_channels=8)
    seen: list[tuple[int, tuple | None]] = []
    real = moss_nn.attention_pytorch

    def spy(q, k, v, heads, mask=None, **kw):
        seen.append((q.shape[1], None if mask is None else tuple(mask.shape)))
        return real(q, k, v, heads, mask=mask, **kw)

    monkeypatch.setattr(moss_nn, "attention_pytorch", spy)
    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.randn(1, 8, 2, 2)])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index")
    monkeypatch.setattr(dynamic_args, "moss_kv_cache", True)
    monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)
    monkeypatch.setattr(dynamic_args, "moss_ref_strength", 0.5)
    with torch.inference_mode():
        dit(torch.randn(1, 8, 2, 2), torch.tensor([500.0]), torch.randn(1, 3, 16))
    masked = [shape for _rows, shape in seen if shape is not None]
    assert masked and all(shape[:3] == (1, 1, 1) and shape[3] == 11 for shape in masked)  # 4 video + 3 text + 4 ref keys
    assert any(shape is None for _rows, shape in seen)  # text/reference rows run unmasked

    seen.clear()
    override_masks: list[torch.Tensor] = []

    def override(func, q, k, v, heads, mask=None, **kw):
        override_masks.append(mask)
        return func(q, k, v, heads, mask=mask, **kw)

    with torch.inference_mode():
        dit(torch.randn(1, 8, 2, 2), torch.tensor([500.0]), torch.randn(1, 3, 16), transformer_options={"optimized_attention_override": override})
    dense_masks = [mask for mask in override_masks if mask is not None]
    assert len(dense_masks) == 2 and all(mask.shape == (1, 1, 11, 11) for mask in dense_masks)

    seen.clear()
    monkeypatch.setattr(dynamic_args, "moss_ref_strength", 1.0)
    with torch.inference_mode():
        dit(torch.randn(1, 8, 2, 2), torch.tensor([500.0]), torch.randn(1, 3, 16))
    assert all(shape is None for _rows, shape in seen)


def test_reference_attention_mode_changes_release_the_cached_ref_kv(monkeypatch):
    """Leaving the KV route — joint method, cache off, or no references — drops
    ``moss_ref_kv`` and the metadata pinning its sources; a miss frees the stale
    buffer before the replacement is prepared."""

    from backend.args import dynamic_args

    dit = _tiny_moss_dit(num_layers=1, dim=32, ffn_dim=64, num_heads=2, text_dim=16, latent_channels=8)
    x, t, ctx = torch.randn(1, 8, 2, 2), torch.tensor([500.0]), torch.randn(1, 3, 16)
    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.randn(1, 8, 2, 2)])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index_timestep_zero_text_start")
    monkeypatch.setattr(dynamic_args, "moss_kv_cache", True)
    monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)
    monkeypatch.setattr(dynamic_args, "moss_ref_strength", 1.0)
    with torch.inference_mode():
        dit(x, t, ctx)
    assert dynamic_args.moss_ref_kv is not None and dit._ref_kv_meta is not None

    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index")  # joint path
    with torch.inference_mode():
        dit(x, t, ctx)
    assert dynamic_args.moss_ref_kv is None and dit._ref_kv_meta is None and dit._ref_kv_refs == ()

    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index_timestep_zero_text_start")
    with torch.inference_mode():
        dit(x, t, ctx)  # reprepares
    assert dynamic_args.moss_ref_kv is not None

    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    with torch.inference_mode():
        dit(x, t, ctx)
    assert dynamic_args.moss_ref_kv is None and dit._ref_kv_meta is None

    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.randn(1, 8, 2, 2)])
    with torch.inference_mode():
        dit(x, t, ctx)
    assert dynamic_args.moss_ref_kv is not None
    monkeypatch.setattr(dynamic_args, "moss_kv_cache", False)
    with torch.inference_mode():
        dit(x, t, ctx)
    assert dynamic_args.moss_ref_kv is None and dit._ref_kv_meta is None


def test_uses_reference_kv_mirrors_the_forward_routing():
    """Control with no explicit method takes the cached timestep-0 route; explicit
    'index'/'index_timestep_zero' (and no method without control) stay joint."""

    from backend.nn.moss_control import uses_reference_kv

    assert uses_reference_kv("index_timestep_zero_text_start", True, False)
    assert uses_reference_kv(None, True, True)
    assert not uses_reference_kv(None, True, False)
    assert not uses_reference_kv("index", True, True)
    assert not uses_reference_kv("index_timestep_zero", True, False)
    assert not uses_reference_kv("index_timestep_zero_text_start", False, True)


def test_reference_attention_control_window_and_memory_estimation(monkeypatch):
    """`active_control_refs` honors start/end windows, and the memory estimate is
    the KV reservation (KV routes only) plus the compact-bias vector and one
    split-attention output workspace whenever any strength is non-unit."""

    from backend.args import dynamic_args
    from backend.nn import moss_control
    from backend.sampling.sampling_function import _reference_inference_memory

    ctrl = moss_control.ControlRefEntry(latent=torch.zeros(1, 8, 2, 2), strength=0.5, start_percent=0.4, end_percent=0.7)
    assert moss_control.active_control_refs((ctrl,), step_percent=0.0) == []
    assert moss_control.active_control_refs((ctrl,), step_percent=0.5) == [(ctrl.latent, 0.5)]
    assert moss_control.active_control_refs((ctrl,), step_percent=0.8) == []

    dit = _tiny_moss_dit(num_layers=2, dim=32, ffn_dim=64, num_heads=2, text_dim=16, latent_channels=8)
    unet = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=dit, computation_dtype=torch.float32),
        model_options={"transformer_options": {moss_control.CONTROL_REFS_KEY: [ctrl]}},
    )
    monkeypatch.setattr(dynamic_args, "moss", True)
    monkeypatch.setattr(dynamic_args, "krea2", False)
    monkeypatch.setattr(dynamic_args, "moss_kv_cache", True)
    monkeypatch.setattr(dynamic_args, "moss_ref_strength", 1.0)
    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.empty(1, 8, 4, 4)])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", None)

    ref_tokens, dim, dtype_bytes = 4 * 4 + 2 * 2, 32, 4
    video_tokens = 4 * 4
    kv_bytes = 1 * 2 * 2 * ref_tokens * dim * dtype_bytes

    # index+control (no explicit method): KV reservation + workspace for the 0.5 control
    expected = int(kv_bytes * 1.5) + 512 * 1024 * 1024 + int((video_tokens + ref_tokens + 512 + 1 * (video_tokens + 512) * dim) * dtype_bytes)
    assert _reference_inference_memory(unet, [1, 8, 4, 4]) == expected

    # explicit 'index' stays joint: no KV reserve, workspace sized with ref rows in q
    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index")
    expected_joint = int((video_tokens + ref_tokens + 512 + 1 * (video_tokens + 512 + ref_tokens) * dim) * dtype_bytes)
    assert _reference_inference_memory(unet, [1, 8, 4, 4]) == expected_joint

    # all-unit strengths: nothing extra beyond the KV reservation
    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index_timestep_zero_text_start")
    unit = SimpleNamespace(
        model=SimpleNamespace(diffusion_model=dit, computation_dtype=torch.float32),
        model_options={"transformer_options": {moss_control.CONTROL_REFS_KEY: [moss_control.ControlRefEntry(latent=torch.zeros(1, 8, 2, 2), strength=1.0)]}},
    )
    assert _reference_inference_memory(unit, [1, 8, 4, 4]) == int(kv_bytes * 1.5) + 512 * 1024 * 1024

    # moss off entirely: zero
    monkeypatch.setattr(dynamic_args, "moss", False)
    assert _reference_inference_memory(unet, [1, 8, 4, 4]) == 0


# endregion


def test_reference_attention_stale_kv_is_dropped_before_reprepare(monkeypatch):
    """On a source change the old KV buffer has no live references by the time
    ``preprocess_refs`` runs — the ~GBs are freed before the new one allocates."""

    import weakref

    from backend.args import dynamic_args

    dit = _tiny_moss_dit(num_layers=1, dim=32, ffn_dim=64, num_heads=2, text_dim=16, latent_channels=8)
    x, t, ctx = torch.randn(1, 8, 2, 2), torch.tensor([500.0]), torch.randn(1, 3, 16)
    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.randn(1, 8, 2, 2)])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index_timestep_zero_text_start")
    monkeypatch.setattr(dynamic_args, "moss_kv_cache", True)
    monkeypatch.setattr(dynamic_args, "moss_ref_kv", None)
    monkeypatch.setattr(dynamic_args, "moss_ref_strength", 1.0)
    with torch.inference_mode():
        dit(x, t, ctx)
    alive = weakref.ref(dynamic_args.moss_ref_kv)
    observed: list[bool] = []
    real = dit.preprocess_refs

    def spy(refs, **kw):
        observed.append(alive() is None)
        return real(refs, **kw)

    monkeypatch.setattr(dit, "preprocess_refs", spy)
    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.randn(1, 8, 2, 2)])  # a different source
    with torch.inference_mode():
        dit(x, t, ctx)
    assert observed == [True] and alive() is None and dynamic_args.moss_ref_kv is not None


def test_reference_attention_override_reserves_the_dense_mask(monkeypatch):
    """With an attention override hooked, the estimate covers the dense (Q,K)
    mask it will actually get — not the split-attention workspace."""

    from backend.args import dynamic_args
    from backend.sampling.sampling_function import _reference_inference_memory

    dit = _tiny_moss_dit(num_layers=2, dim=32, ffn_dim=64, num_heads=2, text_dim=16, latent_channels=8)
    monkeypatch.setattr(dynamic_args, "moss", True)
    monkeypatch.setattr(dynamic_args, "krea2", False)
    monkeypatch.setattr(dynamic_args, "moss_kv_cache", True)
    monkeypatch.setattr(dynamic_args, "moss_ref_strength", 0.5)
    monkeypatch.setattr(dynamic_args, "ref_latents", [torch.empty(1, 8, 4, 4)])
    monkeypatch.setattr(dynamic_args, "moss_reference_method", "index")
    options = {"transformer_options": {"optimized_attention_override": lambda func, *a, **kw: func(*a, **kw)}}
    unet = SimpleNamespace(model=SimpleNamespace(diffusion_model=dit, computation_dtype=torch.float32), model_options=options)
    keys, queries = 4 * 4 + 16 + 512, 4 * 4 + 512 + 16
    assert _reference_inference_memory(unet, [1, 8, 4, 4]) == keys * queries * 4
