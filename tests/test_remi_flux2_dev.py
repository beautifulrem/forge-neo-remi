"""FLUX.2 [dev] (Remi): detection and engine routing next to [klein], the DiT's
forward parity with diffusers ``Flux2Transformer2DModel`` (guidance and a
reference image), the Diffusers <-> BFL converter, Diffusers folders, the
Mistral Small 3.x text encoder (key intake, hidden states 10 / 20 / 30 against
transformers, the prompt template against the tokenizer's chat template) and
the engine's conditioning."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from einops import rearrange

from backend import operations
from backend.args import dynamic_args

HIDDEN, CTX = 256, 64  # 2 heads of 128 (axes 32 x 4)

pytestmark = pytest.mark.usefixtures("clean_dynamic_args")


def _flux2_config(*, guidance=True, hidden=HIDDEN, ctx=CTX, depth=1, single=2):
    return {
        "in_channels": 128, "out_channels": 128, "vec_in_dim": None, "context_in_dim": ctx, "hidden_size": hidden, "mlp_ratio": 3.0, "num_heads": hidden // 128,
        "depth": depth, "depth_single_blocks": single, "axes_dim": [32, 32, 32, 32], "theta": 2000, "patch_size": 1, "qkv_bias": False, "guidance_embed": guidance,
        "txt_ids_dims": [3], "global_modulation": True, "mlp_silu_act": True, "ops_bias": False, "default_ref_method": "index", "ref_index_scale": 10.0,
    }  # fmt: skip


def _tiny_dit(*, guidance=True, seed=0, device="cpu", **kw):
    from backend.nn.flux import IntegratedFluxTransformer2DModel

    with operations.using_forge_operations(device=torch.device(device), dtype=torch.float32, manual_cast_enabled=True):
        dit = IntegratedFluxTransformer2DModel(**_flux2_config(guidance=guidance, **kw)).eval()
    if device != "meta":
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in dit.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.05)
    return dit


def _bfl_names(sd):
    """The DiT's own names -> the BFL / Comfy file names (QK-norm weights are ``scale``)."""

    return {(k[: -len("weight")] + "scale" if k.endswith(("query_norm.weight", "key_norm.weight")) else k): v for k, v in sd.items()}


# region detection, routing and loading


def test_low_bit_storage_quantizes_the_blocks_and_nothing_else():
    from backend.nn.anima_quant import quantize_int8_convrot_state_dict, scale_fp8_state_dict, should_keep_sensitive_weights_precise, should_quantize_on_load

    assert should_quantize_on_load("int8_convrot", "Flux2Transformer2DModel", None, False, torch.bfloat16) is True
    # plain FP8 storage stays what it was: every weight in FP8
    assert should_keep_sensitive_weights_precise("Flux2Transformer2DModel", torch.float8_e4m3fn, torch.bfloat16) is False

    blocks = {f"double_blocks.0.{s}_{m}.weight" for s in ("img", "txt") for m in ("attn.qkv", "attn.proj", "mlp.0", "mlp.2")} | {f"single_blocks.{i}.linear{n}.weight" for i in (0, 1) for n in (1, 2)}
    for quantize, dtype in ((lambda sd: quantize_int8_convrot_state_dict(sd, device=torch.device("cpu")), torch.int8), (lambda sd: scale_fp8_state_dict(sd, fp8_matmul=False, device=torch.device("cpu")), torch.float8_e4m3fn)):
        sd = {k: v.detach().to(torch.bfloat16) for k, v in _tiny_dit().state_dict().items()}
        assert quantize(sd) == len(blocks)
        assert {k for k, v in sd.items() if v.dtype == dtype} == blocks


def test_full_size_dev_layout_routes_to_the_dev_engine():
    import huggingface_guess
    from huggingface_guess import model_list

    from backend.diffusion_engine.flux2 import Flux2
    from backend.diffusion_engine.flux2_dev import Flux2Dev
    from backend.loader import possible_models

    dev = _tiny_dit(device="meta", hidden=6144, ctx=15360, depth=8, single=48)
    sd = {f"model.diffusion_model.{k}": v for k, v in _bfl_names(dev.state_dict()).items()}
    guess = huggingface_guess.guess(sd)
    assert isinstance(guess, model_list.Flux2Dev) and guess.huggingface_repo == "black-forest-labs/FLUX.2-dev"
    cfg = guess.unet_config
    assert (cfg["hidden_size"], cfg["num_heads"], cfg["depth"], cfg["depth_single_blocks"], cfg["context_in_dim"], cfg["in_channels"]) == (6144, 48, 8, 48, 15360, 128)
    assert cfg["guidance_embed"] is True and cfg["global_modulation"] is True and cfg["default_ref_method"] == "index" and cfg["ref_index_scale"] == 10.0
    assert guess.clip_target(sd) == {"mistral3_24b.transformer": "text_encoder"}
    assert Flux2Dev in possible_models and Flux2Dev.matched_guesses == [model_list.Flux2Dev]

    # [klein] keeps its classes and engine: no guidance embedder
    klein = _tiny_dit(device="meta", hidden=4096, ctx=12288, guidance=False)
    guess = huggingface_guess.guess({f"model.diffusion_model.{k}": v for k, v in _bfl_names(klein.state_dict()).items()})
    assert type(guess) is model_list.Flux2K9B and type(guess) in Flux2.matched_guesses


def test_detected_config_loads_the_weights_with_no_missing_or_unexpected_keys():
    import huggingface_guess
    from huggingface_guess import model_list

    from backend.nn.flux import IntegratedFluxTransformer2DModel

    native = _bfl_names(_tiny_dit().state_dict())
    guess = huggingface_guess.guess({f"model.diffusion_model.{k}": v for k, v in native.items()})
    assert isinstance(guess, model_list.Flux2Dev)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        again = IntegratedFluxTransformer2DModel(**guess.unet_config)
    missing, unexpected = again.load_state_dict(dict(native), strict=False)
    assert not missing and not unexpected


def test_bundled_config_folder_matches_the_reference_pipeline():
    from diffusers import DiffusionPipeline

    from backend.loader import HF

    root = f"{HF}/black-forest-labs/FLUX.2-dev"
    config = DiffusionPipeline.load_config(root)
    assert config["_class_name"] == "Flux2Pipeline"
    assert config["text_encoder"] == ["transformers", "Mistral3ForConditionalGeneration"] and config["tokenizer"] == ["transformers", "PixtralProcessor"]
    assert config["transformer"] == ["diffusers", "Flux2Transformer2DModel"] and config["vae"] == ["diffusers", "AutoencoderKLFlux2"]
    with open(f"{root}/transformer/config.json", encoding="utf-8") as file:
        t = json.load(file)
    assert (t["num_layers"], t["num_single_layers"], t["num_attention_heads"], t["joint_attention_dim"], t["guidance_embeds"]) == (8, 48, 48, 15360, True)
    with open(f"{root}/text_encoder/config.json", encoding="utf-8") as file:
        te = json.load(file)["text_config"]
    assert (te["hidden_size"], te["num_hidden_layers"], te["rope_theta"]) == (5120, 40, 1e9)


def test_loader_turns_on_the_flux2_schedule_for_dev(monkeypatch):
    from huggingface_guess import model_list

    import backend.loader as loader

    guess = model_list.Flux2Dev({"image_model": "flux2", "guidance_embed": True})
    guess.model_type = guess.model_type({})
    seen = {}

    class _Engine:
        matched_guesses = [model_list.Flux2Dev]

        def __init__(self, estimated_config, huggingface_components):
            seen["klein"] = dynamic_args.klein
            seen["components"] = sorted(huggingface_components)

    monkeypatch.setattr(loader, "split_state_dict", lambda sd, additional_state_dicts=None: ({}, guess))
    monkeypatch.setattr(loader, "load_huggingface_component", lambda *a: "component")
    monkeypatch.setattr(loader, "possible_models", (_Engine,))
    loader.forge_loader("/models/flux2_dev_fp8mixed.safetensors")
    assert seen == {"klein": True, "components": ["scheduler", "text_encoder", "tokenizer", "transformer", "vae"]}


# endregion

# region the DiT against diffusers


def test_forward_matches_diffusers_with_guidance_and_a_reference():
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

    dit = _tiny_dit()
    ref_model = Flux2Transformer2DModel(patch_size=1, in_channels=128, num_layers=1, num_single_layers=2, attention_head_dim=128, num_attention_heads=2, joint_attention_dim=CTX, guidance_embeds=True).eval()
    diff_sd = convert_flux2_transformer_checkpoint_to_diffusers(_bfl_names(dit.state_dict()))
    missing, unexpected = ref_model.load_state_dict(diff_sd, strict=True)
    assert not missing and not unexpected

    gen = torch.Generator().manual_seed(3)
    B, H, W, L = 1, 3, 4, 5
    x = torch.randn(B, 128, H, W, generator=gen)
    ref = torch.randn(B, 128, 2, 3, generator=gen)
    ctx = torch.randn(B, L, CTX, generator=gen)
    t = torch.tensor([0.7])
    g = torch.tensor([4.0])

    def reference(with_ref):
        tokens = rearrange(x, "b c h w -> b (h w) c")
        ids = torch.cartesian_prod(torch.arange(1), torch.arange(H), torch.arange(W), torch.arange(1))
        if with_ref:
            tokens = torch.cat([tokens, rearrange(ref, "b c h w -> b (h w) c")], dim=1)
            ids = torch.cat([ids, torch.cartesian_prod(torch.tensor([10]), torch.arange(2), torch.arange(3), torch.arange(1))])
        txt_ids = torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(L))
        out = ref_model(hidden_states=tokens, encoder_hidden_states=ctx, timestep=t, img_ids=ids[None], txt_ids=txt_ids[None], guidance=g, return_dict=False)[0]
        return rearrange(out[:, : H * W], "b (h w) c -> b c h w", h=H, w=W)

    with torch.inference_mode():
        plain = dit(x, t, ctx, guidance=g)
        torch.testing.assert_close(plain, reference(False), rtol=1e-4, atol=1e-5)
        other_guidance = dit(x, t, ctx, guidance=torch.tensor([1.5]))
        assert not torch.allclose(other_guidance, plain)  # the guidance embedder is live
        dynamic_args.ref_latents = [ref]
        edited = dit(x, t, ctx, guidance=g)
        torch.testing.assert_close(edited, reference(True), rtol=1e-4, atol=1e-5)
        assert not torch.allclose(edited, plain)


def test_diffusers_conversion_inverts_the_reference_converter():
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers

    from backend.nn.flux2_diffusers import convert_diffusers_flux2_transformer, is_diffusers_flux2_transformer
    from modules_forge.packages.comfy.utils import convert_diffusers_mmdit

    native = _bfl_names(_tiny_dit().state_dict())
    diff = convert_flux2_transformer_checkpoint_to_diffusers(dict(native))
    assert "time_guidance_embed.guidance_embedder.linear_1.weight" in diff and "x_embedder.bias" not in diff
    assert is_diffusers_flux2_transformer(diff) and not is_diffusers_flux2_transformer(native)
    back = convert_diffusers_flux2_transformer(diff)
    assert set(back) == set(native)
    for k in native:
        assert torch.equal(back[k], native[k]), k
    # the generic Diffusers single-file hook reaches it instead of the FLUX.1 map
    converted = convert_diffusers_mmdit(dict(diff), "")
    assert converted is not None and set(converted) == set(native)
    # quantization sidecars follow their weight
    side = convert_diffusers_flux2_transformer({"transformer.single_transformer_blocks.0.attn.to_out.weight_scale": torch.ones(1), "transformer_blocks.0.ff.linear_in.comfy_quant": torch.zeros(2, dtype=torch.uint8)}, output_prefix="p.")
    assert set(side) == {"p.single_blocks.0.linear2.weight_scale", "p.double_blocks.0.img_mlp.0.comfy_quant"}


# endregion

# region Diffusers folders


def _write_sharded(directory, tensors, stem="diffusion_pytorch_model"):
    directory.mkdir(parents=True, exist_ok=True)
    items = sorted(tensors.items())
    half = len(items) // 2
    names = [f"{stem}-00001-of-00002.safetensors", f"{stem}-00002-of-00002.safetensors"]
    for name, part in zip(names, (items[:half], items[half:]), strict=True):
        safetensors.torch.save_file({k: v.contiguous() for k, v in part}, str(directory / name))
    weight_map = {k: names[0] if i < half else names[1] for i, (k, _) in enumerate(items)}
    (directory / f"{stem}.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def _mistral_te(prefix: str, layers: int = 32, width: int = 5120):
    sd = {f"{prefix}embed_tokens.weight": torch.zeros(4, 8), f"{prefix}norm.weight": torch.zeros(width)}
    for i in range(layers):
        sd[f"{prefix}layers.{i}.post_attention_layernorm.weight"] = torch.zeros(width)
        sd[f"{prefix}layers.{i}.self_attn.q_proj.weight"] = torch.zeros(2, 2)
    return sd


def test_dev_pipeline_folder_loads_through_split_state_dict(tmp_path):
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers
    from huggingface_guess import model_list

    from backend.loader import split_state_dict
    from backend.nn.dit_registry import diffusers_checkpoint_info, is_diffusers_checkpoint_dir

    native = _bfl_names(_tiny_dit().state_dict())
    root = tmp_path / "FLUX.2-dev"
    _write_sharded(root / "transformer", convert_flux2_transformer_checkpoint_to_diffusers(dict(native)))
    (root / "model_index.json").write_text(json.dumps({"_class_name": "Flux2Pipeline", "transformer": ["diffusers", "Flux2Transformer2DModel"]}))
    te = _mistral_te("language_model.model.")
    te.update({"language_model.lm_head.weight": torch.zeros(4, 8), "vision_tower.ln_pre.weight": torch.zeros(4), "multi_modal_projector.norm.weight": torch.zeros(4)})
    _write_sharded(root / "text_encoder", te, stem="model")
    (root / "vae").mkdir()
    safetensors.torch.save_file({"decoder.conv_in.weight": torch.zeros(4, 32, 3, 3), "bn.running_mean": torch.zeros(128)}, str(root / "vae" / "diffusion_pytorch_model.safetensors"))

    assert is_diffusers_checkpoint_dir(root) and is_diffusers_checkpoint_dir(root / "transformer")
    arch, primary = diffusers_checkpoint_info(root)
    assert arch == "flux-2/diffusers" and primary.endswith("00001-of-00002.safetensors")

    state_dicts, guess = split_state_dict(str(root))
    assert isinstance(guess, model_list.Flux2Dev) and guess.unet_config["depth_single_blocks"] == 2
    assert set(state_dicts["transformer"]) == set(native)
    te_keys = set(state_dicts["text_encoder"])
    assert "model.embed_tokens.weight" in te_keys and "model.layers.29.self_attn.q_proj.weight" in te_keys
    assert not any(k.startswith(("model.layers.30.", "model.layers.31.", "model.norm.", "lm_head", "vision", "multi_modal")) for k in te_keys)
    assert "bn.running_mean" in state_dicts["vae"]


def test_klein_pipeline_folder_brings_its_qwen3_text_encoder(tmp_path):
    from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers

    from backend.nn.flux2_diffusers import is_flux2_diffusers_dir, load_flux2_diffusers_dir

    root = tmp_path / "FLUX.2-klein-4B"
    native = _bfl_names(_tiny_dit(guidance=False).state_dict())
    _write_sharded(root / "transformer", convert_flux2_transformer_checkpoint_to_diffusers(dict(native)))
    (root / "model_index.json").write_text(json.dumps({"_class_name": "Flux2KleinPipeline", "transformer": ["diffusers", "Flux2Transformer2DModel"]}))
    (root / "text_encoder").mkdir()
    safetensors.torch.save_file({"model.layers.0.post_attention_layernorm.weight": torch.zeros(2560), "model.layers.0.self_attn.q_norm.weight": torch.zeros(128), "lm_head.weight": torch.zeros(2, 2)}, str(root / "text_encoder" / "model.safetensors"))
    assert is_flux2_diffusers_dir(root)
    sd, _ = load_flux2_diffusers_dir(root)
    assert "text_encoders.qwen3_4b.transformer.model.layers.0.self_attn.q_norm.weight" in sd and not any("lm_head" in k for k in sd)
    assert {k[len("model.diffusion_model.") :] for k in sd if k.startswith("model.diffusion_model.")} == set(native)


# endregion

# region the Mistral Small 3.x text encoder


@pytest.mark.parametrize("prefix", ["model.", "language_model.model.", "model.language_model."])
def test_text_encoder_files_route_to_mistral_small_whatever_the_layout(prefix):
    from huggingface_guess import model_list

    from backend.loader import replace_state_dict

    guess = model_list.Flux2Dev({"image_model": "flux2", "guidance_embed": True})
    asd = _mistral_te(prefix, layers=31)
    # Comfy-Org repack extras: the tokenizer blob, the scaled-fp8 marker, quantization sidecars
    asd.update({"tekken_model": torch.zeros(4, dtype=torch.uint8), "scaled_fp8": torch.zeros(0), f"{prefix}layers.3.mlp.down_proj.comfy_quant": torch.zeros(3, dtype=torch.uint8), f"{prefix}layers.3.mlp.down_proj.weight_scale": torch.ones(())})
    sd = replace_state_dict({"text_encoders.mistral3_24b.transformer.model.stale": torch.zeros(1)}, asd, {}, guess, "mistral_3_small_flux2_fp8.safetensors")
    keys = {k[len("text_encoders.mistral3_24b.transformer.") :] for k in sd}
    assert all(k.startswith("text_encoders.mistral3_24b.transformer.model.") for k in sd)
    assert {"model.embed_tokens.weight", "model.layers.29.post_attention_layernorm.weight", "model.layers.3.mlp.down_proj.comfy_quant", "model.layers.3.mlp.down_proj.weight_scale"} <= keys
    assert not any(k.startswith(("model.layers.30.", "model.norm.", "model.stale")) for k in keys)


def test_ernie_ministral_still_routes_to_its_own_encoder():
    from huggingface_guess import model_list

    from backend.loader import replace_state_dict

    guess = model_list.ErnieImage({"image_model": "ernie"})
    sd = replace_state_dict({}, _mistral_te("model.", layers=2, width=3072), {}, guess, "ministral.safetensors")
    assert sd and all(k.startswith("text_encoders.ministral3_3b.transformer.model.") for k in sd)


@pytest.fixture(scope="module")
def mistral_processor(tmp_path_factory):
    from transformers import PixtralProcessor

    from backend.huggingface import prepare_tokenizer_dir
    from backend.loader import HF

    return PixtralProcessor.from_pretrained(prepare_tokenizer_dir(f"{HF}/black-forest-labs/FLUX.2-dev/tokenizer", tmp_path_factory.mktemp("flux2-dev-tokenizer")))


def _reference_ids(processor, prompt):
    """diffusers ``Flux2Pipeline._get_mistral_3_small_prompt_embeds`` tokens (left-padded to 512)."""

    from diffusers.pipelines.flux2.pipeline_flux2 import format_input

    from backend.text_processing.flux2_dev_engine import SYSTEM_MESSAGE

    inputs = processor.apply_chat_template(format_input([prompt], SYSTEM_MESSAGE), add_generation_prompt=False, tokenize=True, return_dict=True, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
    return inputs["input_ids"], inputs["attention_mask"]


def test_text_features_match_transformers_hidden_states_10_20_30(mistral_processor, monkeypatch):
    from diffusers.pipelines.flux2 import system_messages
    from transformers import MistralConfig, MistralModel

    from backend import memory_management
    from backend.nn.llm.mistral3_small import HIDDEN_LAYERS, Mistral3Small24B, Mistral3Small24BConfig, normalize_mistral3_small_key
    from backend.text_processing.flux2_dev_engine import SYSTEM_MESSAGE, Mistral3SmallEngine

    monkeypatch.setattr(memory_management, "text_encoder_device", lambda: torch.device("cpu"))
    assert SYSTEM_MESSAGE == system_messages.SYSTEM_MESSAGE and HIDDEN_LAYERS == (10, 20, 30)

    torch.manual_seed(0)
    dims = {"vocab_size": 131072, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-5, "rope_theta": 1e9}
    hf = MistralModel(MistralConfig(num_hidden_layers=31, attn_implementation="eager", **dims)).eval()  # 31: hidden_states[30] is then un-normed
    with torch.no_grad():
        for p in hf.parameters():
            p.normal_(0.0, 0.2)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        ours = Mistral3Small24B({"text_config": {**dims, "num_hidden_layers": 40}}, config=Mistral3Small24BConfig(**dims)).eval()
    sd = {}
    for k, v in hf.state_dict().items():
        if (nk := normalize_mistral3_small_key(f"language_model.model.{k}")) is not None:
            sd[nk] = v
    missing, unexpected = ours.load_state_dict(sd, strict=False)
    assert not missing and not unexpected and len(ours.model.layers) == 30 and ours.model.norm is None

    engine = Mistral3SmallEngine(ours, mistral_processor)
    prompt = "a red fox [IMG]in the snow, (photo:1.2)"
    ids, mask = _reference_ids(mistral_processor, prompt)
    n = int(mask.sum())
    real = ids[0, -n:].tolist()  # the reference pads on the left
    assert engine.tokenize(prompt.replace("[IMG]", "")) == real and real[0] == 1

    (cond,) = engine([prompt])
    assert cond.shape == (n, 3 * 64)
    with torch.no_grad():
        states = hf(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    expected = torch.stack([states[k] for k in HIDDEN_LAYERS], dim=1).permute(0, 2, 1, 3).reshape(1, 512, 3 * 64)[0, -n:]
    torch.testing.assert_close(cond, expected, rtol=1e-4, atol=1e-4)


def test_engine_conditioning_carries_guidance_and_references(monkeypatch):
    from backend import memory_management
    from backend.diffusion_engine import flux2_dev as engine_module
    from backend.sampling.condition import compile_conditions
    from modules.prompt_parser import SdConditioning, stack_conditioning

    monkeypatch.setattr(memory_management, "load_model_gpu", lambda *a, **k: None)
    engine = engine_module.Flux2Dev.__new__(engine_module.Flux2Dev)
    engine.forge_objects = SimpleNamespace(clip=SimpleNamespace(patcher=object()))
    engine.text_processing_engine_mistral = lambda prompt: [torch.full((3 + i, 8), float(i)) for i in range(len(prompt))]
    engine.ini_latent, engine.ref_latents = "init", ["stitched"]

    monkeypatch.setattr(engine_module, "opts", SimpleNamespace(klein_do_reference=True))
    prompt = SdConditioning(["a fox", "a cat"])
    prompt.distilled_cfg_scale = 3.5
    rows = engine.get_learned_conditioning(prompt)
    assert dynamic_args.ref_latents == ["init", "stitched"] and engine.ini_latent is None
    assert [r["crossattn"].shape for r in rows] == [(3, 8), (4, 8)] and all(float(r["guidance"]) == 3.5 for r in rows)
    compiled = compile_conditions(rows)  # two lengths: two groups
    assert len(compiled) == 2 and all(float(c["model_conds"]["guidance"].cond) == 3.5 for c in compiled)
    same = stack_conditioning([rows[0], rows[0]])
    (one,) = compile_conditions(same)
    assert one["model_conds"]["guidance"].cond.tolist() == [3.5, 3.5] and one["model_conds"]["c_crossattn"].cond.shape == (2, 3, 8)

    monkeypatch.setattr(engine_module, "opts", SimpleNamespace(klein_do_reference=False))
    rows = engine.get_learned_conditioning(SdConditioning(["a fox"]))
    assert dynamic_args.ref_latents == [] and float(rows[0]["guidance"]) == engine_module.DEFAULT_GUIDANCE


# endregion
