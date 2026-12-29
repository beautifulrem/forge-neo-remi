"""Bria Fibo 2.0 (Remi): the released DiT (diffusers ``BriaFibo2Transformer2DModel``,
Comfy-Org/Fibo-2.0's native layout), detection and loading of both layouts and of a
Diffusers folder, numeric parity with the diffusers reference, int8_convrot, the text
encoder's prompt handling, and the engine's edit references."""

from __future__ import annotations

import importlib.util
import json
import os
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch

from backend import operations
from backend.args import dynamic_args
from backend.nn import fibo2
from backend.nn.fibo2 import Fibo2Transformer, convert_diffusers_fibo2_transformer, fibo2_unet_config, gist_count, is_diffusers_fibo2_transformer, is_fibo2_state_dict, is_fibo2_turbo_path
from backend.text_processing import fibo2_engine

REFERENCE = os.path.join(os.path.dirname(__file__), "fixtures", "parity", "bria_fibo2_transformer_reference.py")
TINY = {"in_channels": 32, "dim": 256, "n_layers": 3, "n_refiner_layers": 1, "n_heads": 2, "cap_feat_dim": 48, "injection_layer_ids": (1,), "perceiver_num_layers": 1}


def _reference_module():
    spec = importlib.util.spec_from_file_location("bria_fibo2_transformer_reference", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reference(seed: int = 0, **overrides):
    torch.manual_seed(seed)
    model = _reference_module().BriaFibo2Transformer2DModel(**{**TINY, **overrides}).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.05)
    return model


def _native(state_dict: dict, dtype=torch.float32, **ops_kwargs) -> Fibo2Transformer:
    cfg = dict(fibo2_unet_config(state_dict, ""))
    assert cfg.pop("image_model") == "fibo2"
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=dtype, manual_cast_enabled=True, **ops_kwargs):
        net = Fibo2Transformer(**cfg).eval()
    return net


def pack(x: torch.Tensor) -> torch.Tensor:
    """32-channel latents at /8 -> 128 channels at /16, features (c, dy, dx) as the transformer's patchify."""
    b, c, h, w = x.shape
    return x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


def unpack(x: torch.Tensor, c: int = 32) -> torch.Tensor:
    b, _, h, w = x.shape
    return x.view(b, c, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * 2, w * 2)


@pytest.fixture(autouse=True)
def _clean_refs():
    dynamic_args.ref_latents = []
    yield
    dynamic_args.ref_latents = []


# region the DiT


def test_gist_count_follows_the_text_length():
    assert gist_count(10) == 256 and gist_count(256) == 256
    assert gist_count(300) == 320  # ceil((256 + 44 / 1792 * 256) / 64) * 64
    assert gist_count(2048) == 512 and gist_count(9000) == 512


@pytest.mark.parametrize("text_len", [40, 300])
def test_matches_the_diffusers_reference(text_len):
    ref = _reference()
    sd = ref.state_dict()
    assert is_diffusers_fibo2_transformer(sd) and is_fibo2_state_dict(sd)  # either layout is Fibo 2.0
    native = convert_diffusers_fibo2_transformer(sd)
    assert is_fibo2_state_dict(native) and not is_diffusers_fibo2_transformer(native)
    net = _native(native)
    result = net.load_state_dict(native, strict=True)
    assert not result.missing_keys and not result.unexpected_keys

    torch.manual_seed(1)
    latents, text = torch.randn(1, 32, 8, 12), torch.randn(1, 2, text_len, 48)
    context = text.permute(0, 2, 1, 3).flatten(2)  # (B, L, bundles * dim): the order the text engine bundles in
    references = [torch.randn(1, 32, 4, 6), torch.randn(1, 32, 6, 4)]
    with torch.no_grad():
        for refs in ([], references[:1], references):
            for sigma in (0.95, 0.3):
                t = torch.tensor([sigma])
                expected = ref(latents, t, text, context_latents=refs or None, return_dict=False)[0]
                got = unpack(net(pack(latents), t, context, ref_latents=[pack(r) for r in refs]))
                assert torch.isfinite(got).all()
                torch.testing.assert_close(got, expected, atol=2e-5, rtol=1e-4)


def test_zero_padded_feed_forward_is_the_same_network():
    # Comfy-Org's repack pads the SwiGLU width with zeros (9536 -> 9728); the padded net computes the same
    ref = _reference()
    native = convert_diffusers_fibo2_transformer(ref.state_dict())
    padded = {}
    for key, value in native.items():
        if key.endswith(("feed_forward.w13.weight", "ffn.w13.weight")):
            gate, up = value.chunk(2)
            zeros = torch.zeros(64, value.shape[1])
            value = torch.cat((gate, zeros, up, zeros))
        elif key.endswith(("feed_forward.w2.weight", "ffn.w2.weight")):
            value = torch.cat((value, torch.zeros(value.shape[0], 64)), dim=1)
        padded[key] = value
    a, b = _native(native), _native(padded)
    assert b.layers[0].feed_forward.w2.weight.shape[1] == a.layers[0].feed_forward.w2.weight.shape[1] + 64
    a.load_state_dict(native, strict=True)
    b.load_state_dict(padded, strict=True)
    x, ctx = torch.randn(1, 128, 4, 6), torch.randn(1, 20, 96)
    with torch.no_grad():
        torch.testing.assert_close(a(x, torch.tensor([0.5]), ctx), b(x, torch.tensor([0.5]), ctx), atol=1e-5, rtol=1e-4)


def test_references_come_from_dynamic_args_and_base_context_runs_the_noisiest_steps():
    native = convert_diffusers_fibo2_transformer(_reference().state_dict())
    net = _native(native)
    net.load_state_dict(native, strict=True)
    x, ctx, base = torch.randn(1, 128, 4, 6), torch.randn(1, 20, 96), torch.randn(1, 12, 96)
    ref = torch.randn(1, 128, 3, 3)
    with torch.no_grad():
        plain = net(x, torch.tensor([0.5]), ctx)
        dynamic_args.ref_latents = [ref]
        edited = net(x, torch.tensor([0.5]), ctx)
        assert not torch.allclose(plain, edited)
        torch.testing.assert_close(edited, net(x, torch.tensor([0.5]), ctx, ref_latents=[ref]))
        dynamic_args.ref_latents = []
        # above sigma 0.9 a caption with text images runs on its base caption, below on the full one
        torch.testing.assert_close(net(x, torch.tensor([0.95]), ctx, fibo_base_context=base), net(x, torch.tensor([0.95]), base))
        torch.testing.assert_close(net(x, torch.tensor([0.5]), ctx, fibo_base_context=base), plain)


# endregion

# region detection and loading


def _guess(sd):
    import huggingface_guess

    return huggingface_guess.guess(sd)


@pytest.mark.parametrize("layout", ["native", "diffusers"])
@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_single_files_route_to_fibo2_and_load_every_key(tmp_path, layout, prefix):
    from huggingface_guess import model_list

    from backend.diffusion_engine.fibo import Fibo2 as Fibo2Engine
    from backend.loader import possible_models, split_state_dict

    diffusers_sd = _reference().state_dict()
    sd = diffusers_sd if layout == "diffusers" else convert_diffusers_fibo2_transformer(diffusers_sd)
    path = tmp_path / "fibo2_edit_turbo_bf16.safetensors"
    safetensors.torch.save_file({prefix + k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}, str(path))

    state_dicts, guess = split_state_dict(str(path))
    assert isinstance(guess, model_list.Fibo2) and guess.huggingface_repo == "briaai/Fibo-2.0-dev"
    assert guess.unet_config["injection_layers"] == [1] and guess.unet_config["dim"] == 256
    assert guess.sampling_settings["shift"] == 1.15 and guess.clip_target == {"qwen3vl_4b.transformer": "text_encoder"}
    assert Fibo2Engine in possible_models and model_list.Fibo2 in Fibo2Engine.matched_guesses
    assert is_fibo2_turbo_path(path) and not is_fibo2_turbo_path(tmp_path / "fibo2_dev_bf16.safetensors")

    transformer_sd = state_dicts["transformer"]
    net = _native(transformer_sd)
    result = net.load_state_dict(transformer_sd, strict=False)
    assert not result.missing_keys and not result.unexpected_keys


def test_zimage_is_not_taken_for_fibo2():
    from backend.nn.zimage_diffusers import is_diffusers_zimage_transformer

    assert not is_diffusers_zimage_transformer(_reference().state_dict())


def test_diffusers_folder_loads_with_its_components(tmp_path):
    from huggingface_guess import model_list

    from backend.loader import split_state_dict
    from backend.nn.dit_registry import is_diffusers_checkpoint_dir

    for name in ("Fibo-2.0-dev", "Fibo-2.0-edit-turbo"):
        folder = tmp_path / name
        (folder / "transformer").mkdir(parents=True)
        (folder / "model_index.json").write_text(json.dumps({"_class_name": "BriaFibo2Pipeline", "transformer": ["diffusers", "BriaFibo2Transformer2DModel"]}), encoding="utf-8")
        (folder / "transformer" / "config.json").write_text(json.dumps({"_class_name": "BriaFibo2Transformer2DModel"}), encoding="utf-8")
        safetensors.torch.save_file({k: v.contiguous() for k, v in _reference().state_dict().items()}, str(folder / "transformer" / "diffusion_pytorch_model.safetensors"))
        assert is_diffusers_checkpoint_dir(folder)

        sd, metadata = fibo2.load_fibo2_diffusers_dir(folder)
        assert metadata["license"] == "CC-BY-NC-4.0" and metadata["commercial_use"] == "false"
        assert (metadata.get("fibo_variant") == "edit_turbo") == ("turbo" in name)
        assert "model.diffusion_model.layers.0.attention.qkv.weight" in sd

        state_dicts, guess = split_state_dict(str(folder))
        assert isinstance(guess, model_list.Fibo2)
        net = _native(state_dicts["transformer"])
        result = net.load_state_dict(state_dicts["transformer"], strict=False)
        assert not result.missing_keys and not result.unexpected_keys


def test_hf_cache_snapshot_names_the_variant():
    assert is_fibo2_turbo_path(os.path.join("hub", "models--briaai--Fibo-2.0-edit-turbo", "snapshots", "abc123"))
    assert not is_fibo2_turbo_path(os.path.join("hub", "models--briaai--Fibo-2.0-dev", "snapshots", "abc123"))
    assert is_fibo2_turbo_path(os.path.join("models", "Fibo-2.0-edit-turbo", "transformer"))


def test_local_config_folder_has_every_component(tmp_path):
    from diffusers import DiffusionPipeline
    from transformers import AutoTokenizer

    from backend.huggingface import prepare_tokenizer_dir
    from backend.loader import HF

    root = os.path.join(HF, "briaai", "Fibo-2.0-dev")
    index = DiffusionPipeline.load_config(root)
    assert index["transformer"] == ["diffusers", "BriaFibo2Transformer2DModel"] and index["vae"] == ["diffusers", "AutoencoderKLFlux2"]
    assert index["text_encoder"] == ["transformers", "Qwen3VLModel"]
    with open(os.path.join(root, "transformer", "config.json"), encoding="utf-8") as file:
        config = json.load(file)
    assert config["injection_layer_ids"] == [6, 14, 22, 30, 38] and config["cap_feat_dim"] == 7680
    # vocab.json / merges.txt ship compressed: a fresh checkout has them only once prepared, as the loader does
    tokenizer = AutoTokenizer.from_pretrained(prepare_tokenizer_dir(os.path.join(root, "tokenizer"), tmp_path / "tokenizer"))
    ids = tokenizer(fibo2_engine.TEMPLATE.format(fibo2_engine.VISION_MARKER))["input_ids"]
    assert ids[0] == 151644 and fibo2_engine.IMAGE_PAD in ids


def test_int8_convrot_checkpoint_loads_through_comfy_quant():
    from backend.nn.anima_quant import quantize_int8_convrot_state_dict
    from backend.nn.dit_capabilities_ext import register_extended_dit_capabilities
    from backend.state_dict import detect_quantization, load_state_dict

    register_extended_dit_capabilities()
    native = {k: v.to(torch.bfloat16) for k, v in convert_diffusers_fibo2_transformer(_reference().state_dict()).items()}
    quantized = dict(native)
    # the main and refiner attention take in_features 256: the ConvRot group; the rest stays bf16
    assert quantize_int8_convrot_state_dict(quantized) > 0
    assert quantized["layers.0.attention.qkv.weight"].dtype == torch.int8
    assert quantized["x_embedder.weight"].dtype == torch.bfloat16 and "x_embedder.comfy_quant" not in quantized
    quantized["layers.0.attention.comfy_attention.config"] = torch.zeros(4, dtype=torch.uint8)  # Comfy-Org sidecar

    quant_config = detect_quantization(quantized, is_unet=True)
    assert quant_config is not None
    quant_config.pop("layout")
    net = _native(quantized, dtype=torch.bfloat16, sd_dtype=torch.bfloat16, extra_dtype=quant_config)
    load_state_dict(net, quantized)
    reference = _native(native, dtype=torch.bfloat16)
    reference.load_state_dict(native, strict=True)
    x, ctx = torch.randn(1, 128, 4, 6, dtype=torch.bfloat16), torch.randn(1, 20, 96, dtype=torch.bfloat16)
    with torch.no_grad():
        out, expected = net(x, torch.tensor([0.5]), ctx).float(), reference(x, torch.tensor([0.5]), ctx).float()
    assert torch.isfinite(out).all()
    assert (out - expected).abs().mean() < 0.1 * expected.abs().mean()


# endregion

# region the text encoder's prompt


def test_caption_is_cleaned_as_training_saw_it():
    prompt = json.dumps({"short_description": "a cat", "objects": [], "lighting": {"conditions": "", "direction": "left"}, "aesthetics": {"aesthetic_score": 9, "mood": "calm"}, "aesthetic_score": 7, "style_medium": "photo"})
    text, drawn = fibo2_engine.build_prompt(prompt)
    # keys in their order, compact, empty values and scores dropped
    assert text == '{"short_description":"a cat","lighting":{"direction":"left"},"aesthetics":{"mood":"calm"},"style_medium":"photo"}'
    assert drawn == []
    assert fibo2_engine.build_prompt("a cat in the snow") == ("a cat in the snow", [])
    assert fibo2_engine.build_prompt('{"short_description":"blank","text_render":[]}')[0] == '{"short_description":"blank","text_render":[]}'


def test_text_render_entries_get_their_images():
    prompt = json.dumps({"short_description": "a sign", "text_render": [{"text": "OPEN", "location": "center"}, {"text": ""}]}, ensure_ascii=False)
    text, drawn = fibo2_engine.build_prompt(prompt)
    assert drawn == ["OPEN"] and text.count(fibo2_engine.VISION_MARKER) == 1
    assert '"image_tokens":"<|vision_start|><|image_pad|><|vision_end|>"' in text
    base, none = fibo2_engine.build_prompt(prompt, text_images=False)
    assert none == [] and '"image_tokens":""' in base
    image = fibo2_engine.draw_text_image("OPEN")
    assert image.shape[0] == 1 and image.shape[-1] == 3 and image.min() < 0.5 < image.max()


def test_edit_prompts_wrap_the_images():
    assert fibo2_engine.build_prompt("make it night", 1)[0] == '{"image":"<|vision_start|><|image_pad|><|vision_end|>","edit_instruction":"make it night"}'
    text = fibo2_engine.build_prompt(json.dumps({"edit_instruction": "swap them", "short_description": "two dogs"}), 2)[0]
    assert text == '{"image_1":"<|vision_start|><|image_pad|><|vision_end|>","image_2":"<|vision_start|><|image_pad|><|vision_end|>","structured_caption":{"short_description":"two dogs"},"edit_instruction":"swap them"}'


def test_negative_and_empty_prompts():
    chat = fibo2_engine.Fibo2TextEngine.chat
    assert chat("", negative=True) == fibo2_engine.TEMPLATE.format(fibo2_engine.NULL_CAPTION)
    assert chat("", negative=False) == fibo2_engine.TEMPLATE.format(fibo2_engine.NULL_CAPTION)
    raw = '{"short_description": "blurry", "objects": []}'
    assert chat(raw, negative=True) == fibo2_engine.TEMPLATE.format(raw)  # written, not cleaned


def test_trained_sizes_and_qwen_grid():
    assert fibo2_engine.trained_size(1.0) == (1024, 1024)
    w, h = fibo2_engine.trained_size(16 / 9)
    assert w % 16 == 0 and h % 16 == 0 and 0.9 * 2**20 <= w * h <= 1.1 * 2**20 and abs(w / h - 16 / 9) < 0.02
    image = torch.rand(1, 1000, 600, 3)
    thumb = fibo2_engine.thumbnail(image)
    assert max(thumb.shape[1:3]) == 768
    grid = fibo2_engine.to_qwen_grid(thumb)
    assert grid.shape[1] % 32 == 0 and grid.shape[2] % 32 == 0
    crop = fibo2_engine.crop_to(image, 512, 512)
    assert crop.shape == (1, 512, 512, 3)


class _FakeSDClip:
    def __init__(self, seen):
        self.seen = seen

    def encode_token_weights(self, tokens):
        n = len(tokens[0])
        self.seen.append([t[0] for t in tokens[0]])
        return (torch.randn(1, len(fibo2_engine.TAP_LAYERS), n, 2560) * 3.0, None)


def test_engine_bundles_unit_rms_layers_and_sends_images():
    seen = []
    engine = fibo2_engine.Fibo2TextEngine.__new__(fibo2_engine.Fibo2TextEngine)
    engine.text_encoder = _FakeSDClip(seen)
    engine.tokenizer = SimpleNamespace(tokenize_with_weights=lambda text, disable_weights=True: [[(151644, 1.0), (151655, 1.0), (151655, 1.0), (872, 1.0)]])

    [cond] = engine(["make it night"], images=[torch.rand(1, 64, 96, 3)])
    assert cond.shape == (4, fibo2_engine.CONTEXT_DIM) and cond.dtype == torch.bfloat16
    rms = cond.float().view(4, 18, 2560).pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=2e-2, rtol=0)
    image_tokens = [t for t in seen[0] if isinstance(t, dict)]
    assert len(image_tokens) == 1 and image_tokens[0]["data"].shape[1] % 32 == 0  # one image, one marker filled

    [cond] = engine([json.dumps({"short_description": "a sign", "text_render": [{"text": "OPEN"}]})])
    assert isinstance(cond, dict) and set(cond) == {"crossattn", "fibo_base_context"}


# endregion

# region the engine


def _engine(monkeypatch):
    from backend import memory_management
    from backend.diffusion_engine import fibo as fibo_engine

    monkeypatch.setattr(memory_management, "load_model_gpu", lambda *_a, **_k: None)
    monkeypatch.setattr(fibo_engine, "opts", SimpleNamespace(fibo_do_reference=True))
    engine = fibo_engine.Fibo2.__new__(fibo_engine.Fibo2)
    engine.ref_latents, engine.ini_latent, engine._reference_cache = [], None, None
    engine.is_wan = False
    calls = []
    engine.text_processing_engine_qwen = lambda prompt, images=(), negative=False: calls.append((list(prompt), len(images), negative)) or [torch.zeros(4, 96)]
    encoded = []

    class _VAE:
        first_stage_model = SimpleNamespace(process_in=lambda t: t)

        def encode(self, image):
            encoded.append(tuple(image.shape))
            return torch.zeros(image.shape[0], 128, image.shape[1] // 16, image.shape[2] // 16)

    engine.forge_objects = SimpleNamespace(clip=SimpleNamespace(patcher=None), vae=_VAE())
    return engine, calls, encoded


class _Prompt(list):
    def __init__(self, items, negative, width=768, height=512):
        super().__init__(items)
        self.is_negative_prompt, self.width, self.height = negative, width, height


def test_engine_edits_with_the_cropped_reference(monkeypatch):
    engine, calls, encoded = _engine(monkeypatch)
    engine.encode_first_stage(torch.rand(1, 3, 600, 900) * 2 - 1)
    assert engine.ini_latent is not None and engine.ini_latent.shape == (1, 600, 900, 3)

    engine.get_learned_conditioning(_Prompt([""], negative=True))
    engine.get_learned_conditioning(_Prompt(["make it night"], negative=False))
    # the img2img latent, then the image to edit cropped to the result's size, encoded once; the negative stays text only
    assert encoded == [(1, 600, 900, 3), (1, 512, 768, 3)]
    assert calls == [([""], 0, True), (["make it night"], 1, False)]
    assert len(dynamic_args.ref_latents) == 1 and dynamic_args.ref_latents[0].shape == (1, 128, 32, 48)
    assert engine.ini_latent is None

    # a generation afterwards drops the references
    engine.get_learned_conditioning(_Prompt(["a cat"], negative=False))
    assert dynamic_args.ref_latents == [] and calls[-1] == (["a cat"], 0, False)


def test_engine_crops_several_images_to_their_trained_sizes(monkeypatch):
    engine, calls, encoded = _engine(monkeypatch)
    engine.ref_latents = [torch.rand(1, 400, 400, 3), torch.rand(1, 300, 600, 3)]
    engine.get_learned_conditioning(_Prompt(["swap them"], negative=False))
    assert encoded == [(1, 1024, 1024, 3), (1, *reversed(fibo2_engine.trained_size(2.0)), 3)]
    assert calls == [(["swap them"], 2, False)]


# endregion

# region the prompt path


def test_vgl_captions_pass_the_prompt_parser_as_written():
    """A JSON Builder / PUP caption is JSON content: "AND", brackets and colons in it are not composable
    diffusion or prompt editing (modules/prompt_parser.py), which still apply to every other prompt."""
    from modules import extra_networks, prompt_parser

    caption = {"short_description": "a sign reading OPEN AND CLOSED [24/7] (neon)", "objects": [{"description": "a cat [old:young:0.5] | stray", "location": "center"}], "text_render": [{"text": "OPEN AND CLOSED", "location": "center"}]}
    for prompt in (json.dumps(caption, separators=(",", ":")), json.dumps(caption, indent=2), json.dumps(caption) + "\n<lora:fibo_turbo:1>"):
        prompts, _ = extra_networks.parse_prompts([prompt])
        indexes, flat, _ = prompt_parser.get_multicond_prompt_list(prompts)
        assert indexes == [[(0, 1.0)]] and len(flat) == 1
        [[(steps, text)]] = prompt_parser.get_learned_conditioning_prompt_schedules(flat, 20)
        assert steps == 20 and json.loads(text) == caption
        assert fibo2_engine.build_prompt(text)[1] == ["OPEN AND CLOSED"]

    assert prompt_parser.get_multicond_prompt_list(["a cat AND a dog"])[0] == [[(0, 1.0), (1, 1.0)]]
    assert prompt_parser.get_learned_conditioning_prompt_schedules(["a [b:3]"], 10)[0] == [[3, "a "], [10, "a b"]]
    assert not prompt_parser.is_json_object_prompt("{not json") and not prompt_parser.is_json_object_prompt('["a"]')


def test_toggling_the_reference_option_encodes_the_prompt_again():
    """Fibo 2.0 encodes the images to edit into the prompt tokens, so a conditioning cached by an edit
    must not serve the same prompt and image once "[Fibo 2.0] Enable Reference" is off (and back)."""
    from remi.testing import webui_state

    with webui_state() as state:
        from modules import initialize_util
        from modules.processing import StableDiffusionProcessing, StableDiffusionProcessingTxt2Img

        initialize_util.configure_opts_onchange()
        caches = (StableDiffusionProcessing.cached_c, StableDiffusionProcessing.cached_uc, StableDiffusionProcessingTxt2Img.cached_hr_c, StableDiffusionProcessingTxt2Img.cached_hr_uc)
        try:
            for value in (False, True):
                for cache in caches:
                    cache[:] = [("edit the photo",), "cond with the image tokens", {}]
                dynamic_args.ref_latents.append(torch.zeros(1))
                assert state.opts.set("fibo_do_reference", value)
                assert all(cache == [None, None, None] for cache in caches)
                assert dynamic_args.ref_latents == []
        finally:
            for cache in caches:
                cache[:] = [None, None, None]
            dynamic_args.ref_latents.clear()


def test_the_reference_option_keys_the_conditioning_cache(monkeypatch):
    """A per-request override (API ``override_settings``, an X/Y/Z axis) sets the option without its
    onchange: the cached conditioning is keyed on it instead, for a Fibo model only."""
    from remi.testing import webui_state

    with webui_state() as state:
        from modules import processing
        from modules.processing import StableDiffusionProcessing

        monkeypatch.setattr(processing, "opts", state.opts)
        p = SimpleNamespace(width=1024, height=1024, distilled_cfg_scale=3.5)
        keys = {}
        for fibo in (False, True):
            monkeypatch.setattr(dynamic_args, "fibo", fibo, raising=False)
            for value in (True, False):
                state.opts.data["fibo_do_reference"] = value
                keys[fibo, value] = StableDiffusionProcessing.cached_params(p, ["edit the photo"], 4, {}, None)
        assert keys[True, True] != keys[True, False]
        assert keys[False, True] == keys[False, False]


# endregion
