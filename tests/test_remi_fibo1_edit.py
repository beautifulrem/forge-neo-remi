"""Bria Fibo-Edit 1.0 / 1.5 (base, turbo), Fibo-lite and FIBO 1.5 on Remi's FIBO v1 DiT: the images to
edit as extra image tokens (against diffusers' ``BriaFiboTransformer2DModel`` fed the edit pipeline's
token and RoPE-id layout), their size and native mask, variant detection (Diffusers folders, single
files), the engine's reference flow, workflow advice, and diffusers / PEFT LoRAs on the DiT.

The installed diffusers (0.37) has ``BriaFiboEditPipeline`` with one image to edit; diffusers main
(#14566) takes up to four, each encoded at its own size (``_vae_safe_dims``) with RoPE time id 1, 2, ...
That layout is spelled out here (the pipeline file is CC BY-NC, so it is not vendored); the per-image
helpers come from the installed pipeline."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import safetensors.torch
import torch

from backend.nn.fibo1 import (
    FIBO1_MAX_REFERENCES,
    Fibo1Transformer,
    detect_fibo1_variant,
    fibo1_mask_reference,
    fibo1_reference_size,
    fibo1_unet_config,
)

TINY_DIT = {"patch_size": 1, "in_channels": 8, "num_layers": 2, "num_single_layers": 3, "attention_head_dim": 16, "num_attention_heads": 2, "joint_attention_dim": 24, "axes_dims_rope": [4, 6, 6], "text_encoder_dim": 12}


def _reference_dit(seed: int = 0):
    from diffusers import BriaFiboTransformer2DModel

    torch.manual_seed(seed)
    model = BriaFiboTransformer2DModel(**TINY_DIT).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
    return model


def _native_dit(state_dict: dict) -> Fibo1Transformer:
    from backend import operations

    cfg = dict(fibo1_unet_config(state_dict))
    cfg.pop("image_model")
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        net = Fibo1Transformer(**cfg, axes_dims_rope=tuple(TINY_DIT["axes_dims_rope"])).eval()
    net.load_state_dict(state_dict, strict=True)
    return net


def _pipeline_ids(index: int, height: int, width: int) -> torch.Tensor:
    """The edit pipeline's ids of an image: ``_prepare_latent_image_ids``, then axis 0 = its index (0: the result)."""
    from diffusers.pipelines.bria_fibo.pipeline_bria_fibo_edit import BriaFiboEditPipeline

    ids = BriaFiboEditPipeline._prepare_latent_image_ids(1, height, width, "cpu", torch.float32)
    ids[..., 0] = index
    return ids


def _pack(latent: torch.Tensor) -> torch.Tensor:
    from diffusers.pipelines.bria_fibo.pipeline_bria_fibo_edit import BriaFiboEditPipeline

    B, C, H, W = latent.shape
    return BriaFiboEditPipeline._pack_latents_no_patch(latent, B, C, H, W)


# region the DiT against diffusers' with the edit pipeline's layout


@pytest.mark.parametrize("ref_sizes", [[(3, 5)], [(3, 5), (4, 2)], [(2, 2), (3, 3), (5, 4), (1, 6)]])
def test_dit_with_images_to_edit_matches_the_pipelines_layout(ref_sizes):
    reference = _reference_dit()
    net = _native_dit(reference.state_dict())

    B, C, H, W, L, S = 2, 8, 3, 5, 6, 4
    torch.manual_seed(1)
    hidden = torch.randn(B, L, S, 12)
    x, sigma = torch.randn(B, C, H, W), torch.tensor([0.8, 0.2])
    refs = [torch.randn(1, C, h, w) for h, w in ref_sizes]  # one image to edit for the batch: the pipeline repeats it
    blocks = TINY_DIT["num_layers"] + TINY_DIT["num_single_layers"]
    layers = [hidden[:, :, i] for i in range(S)] + [hidden[:, :, -1]] * (blocks - S)

    tokens = torch.cat([_pack(x), *(_pack(r).repeat(B, 1, 1) for r in refs)], dim=1)
    img_ids = torch.cat([_pipeline_ids(0, H, W), *(_pipeline_ids(k, *r.shape[-2:]) for k, r in enumerate(refs, start=1))])
    with torch.no_grad():
        expected = reference(
            hidden_states=tokens,
            encoder_hidden_states=torch.cat((hidden[:, :, -1], hidden[:, :, -2]), dim=-1),
            text_encoder_layers=layers,
            timestep=sigma * 1000,
            img_ids=img_ids,
            txt_ids=torch.zeros(L, 3),
            return_dict=False,
        )[0][:, : H * W]  # the pipeline steps only the generated tokens
        out = net(x, sigma, hidden.flatten(2), ref_latents=refs)
        plain = net(x, sigma, hidden.flatten(2), ref_latents=[])
    torch.testing.assert_close(out, expected.transpose(1, 2).reshape(B, C, H, W), atol=3e-5, rtol=1e-5)
    assert not torch.allclose(out, plain, atol=1e-3)  # the images to edit matter


def test_dit_reads_the_engines_references_and_caps_them(monkeypatch):
    from backend.args import dynamic_args

    net = _native_dit(_reference_dit().state_dict())
    torch.manual_seed(2)
    x, ctx, sigma = torch.randn(1, 8, 2, 3), torch.randn(1, 4, 3 * 12), torch.tensor([0.5])
    refs = [torch.randn(1, 8, 2, 2) for _ in range(FIBO1_MAX_REFERENCES + 1)]
    monkeypatch.setattr(dynamic_args, "ref_latents", refs)
    with torch.no_grad():
        implicit = net(x, sigma, ctx)
        explicit = net(x, sigma, ctx, ref_latents=refs[:FIBO1_MAX_REFERENCES])
        monkeypatch.setattr(dynamic_args, "ref_latents", [])
        none = net(x, sigma, ctx)
    torch.testing.assert_close(implicit, explicit)
    assert not torch.allclose(implicit, none, atol=1e-3)


# endregion

# region the image to edit: size and native mask


@pytest.mark.parametrize(
    ("size", "expected"),
    [((1024, 1024), (1024, 1024)), ((512, 384), (512, 384)), ((500, 333), (496, 336)), ((1500, 1000), (1248, 832)), ((4000, 1000), (2048, 512)), ((8, 8), (16, 16))],
)
def test_reference_size_is_the_pipelines(size, expected):
    # diffusers main ``_vae_safe_dims``: scale = min(1, 1024 / sqrt(w * h)); each side round(side * scale / 16) * 16, at least 16
    assert fibo1_reference_size(*size) == expected


def test_native_mask_is_the_pipelines_gray_composite():
    from diffusers.pipelines.bria_fibo.pipeline_bria_fibo_edit import paste_mask_on_image
    from PIL import Image

    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    mask = np.zeros((24, 32), dtype=np.uint8)
    mask[4:14, 6:20] = 255
    mask[16:20, 2:30] = 100  # a soft edge blends
    expected = np.asarray(paste_mask_on_image(Image.fromarray(mask, "L"), Image.fromarray(pixels)), dtype=np.float32) / 255.0

    image = torch.from_numpy(pixels).float().div(255).movedim(-1, 0)[None] * 2 - 1
    out = fibo1_mask_reference(image, torch.from_numpy(mask).float() / 255.0)
    torch.testing.assert_close(out[0].movedim(0, -1).add(1).div(2), torch.from_numpy(expected), atol=1.5 / 255, rtol=0)


# endregion

# region variants: Diffusers folders, single files


@pytest.mark.parametrize(
    ("path", "metadata", "variant"),
    [
        ("/m/FIBO", {}, "base"),
        ("/m/Fibo-1.5", {"fibo1_pipeline": "BriaFiboPipeline", "fibo1_name_or_path": "briaai/GAIA-Alpha-Diffusers"}, "1.5"),  # the official folder's model_index
        ("/hub/models--briaai--Fibo-1.5/snapshots/abc", {"fibo1_pipeline": "BriaFiboPipeline"}, "1.5"),
        ("/m/FIBO-v1.5_fp8.safetensors", {}, "1.5"),
        ("/m/fibo-15b.safetensors", {}, "base"),
        ("/m/Fibo-lite", {}, "lite"),
        ("/m/whatever", {"fibo1_pipeline": "BriaFiboPipeline", "fibo1_name_or_path": "briaai/Fibo-lite"}, "lite"),
        ("/m/Fibo-Edit", {"fibo1_pipeline": "BriaFiboEditPipeline", "fibo1_name_or_path": "briaai/fibo-edit-dev-1024-137k"}, "edit"),
        ("/m/somefolder", {"fibo1_pipeline": "BriaFiboEditPipeline", "fibo1_name_or_path": "briaai/Fibo-Edit-1.5-base"}, "edit"),
        ("/m/somefolder", {"fibo1_pipeline": "BriaFiboEditPipeline", "fibo1_name_or_path": "briaai/Fibo-Edit-1.5-turbo"}, "edit-turbo"),
        ("/hub/models--ml-resources--Fibo-Edit-1.5-turbo/snapshots/abc/transformer", {}, "edit-turbo"),
        ("/m/fibo_edit_1.5_base_bf16.safetensors", {}, "edit"),
        ("/m/Fibo-Edit-1.5-turbo.safetensors", {}, "edit-turbo"),
        ("/m/fibo-lite-bf16.safetensors", {}, "lite"),
        ("/m/fibo-1.5-bf16.safetensors", {}, "1.5"),
        ("/m/fibo-1.5-bf16.safetensors", {"fibo1_variant": "base"}, "base"),  # declared wins
        ("/m/credited.safetensors", {"fibo1_variant": "edit-turbo"}, "edit-turbo"),
        ("/m/fibonacci-editor.safetensors", {}, "base"),  # neither "edit" nor "lite" as a word
    ],
)
def test_variant_detection(path, metadata, variant):
    assert detect_fibo1_variant(path, metadata) == variant


def _tiny_bf16_dit() -> dict[str, torch.Tensor]:
    return {k: v.to(torch.bfloat16).contiguous() for k, v in _reference_dit().state_dict().items()}


def test_official_releases_are_known_by_their_weights_whatever_their_name(monkeypatch):
    """FIBO 1.0 and 1.5 share every config: a 1.5 renamed to "model-a" must still be 1.5 (else it
    gets 1.0's 30 steps / CFG 5 and burns). The fingerprint is the same for a bf16, fp32 or fp16
    copy; an fp8 copy has none and falls back to the name."""

    from backend.nn import fibo1

    sd = _tiny_bf16_dit()
    fingerprint = fibo1.fibo1_fingerprint(sd)
    assert fingerprint and len(fingerprint) == 16
    assert fibo1.fibo1_fingerprint({f"model.diffusion_model.{k}": v.float() for k, v in sd.items()}) == fingerprint  # prefixed, fp32
    monkeypatch.setitem(fibo1.FIBO1_RELEASES, fingerprint, ("Fibo-1.5", "1.5"))
    assert detect_fibo1_variant("/m/model-a", {"fibo1_pipeline": "BriaFiboPipeline", "fibo1_name_or_path": "briaai/GAIA-Alpha-Diffusers"}, sd) == "1.5"
    assert detect_fibo1_variant("/m/Fibo-Edit-turbo.safetensors", {}, sd) == "1.5"  # the weights win over a wrong name
    assert detect_fibo1_variant("/m/model-a", {"fibo1_variant": "base"}, sd) == "base"  # a declared variant wins
    fp8 = {k: (v.to(torch.float8_e4m3fn) if k.startswith("proj_out.") else v) for k, v in sd.items()}
    assert fibo1.fibo1_fingerprint(fp8) is None
    assert detect_fibo1_variant("/m/model-a", {}, fp8) == "base" and detect_fibo1_variant("/m/fibo-1.5-fp8", {}, fp8) == "1.5"
    assert fibo1.fibo1_fingerprint({k: v for k, v in sd.items() if k != "proj_out.bias"}) is None


def test_release_table_is_well_formed():
    from backend.nn.fibo1 import FIBO1_RELEASES, FIBO1_VARIANTS

    assert {release for release, _ in FIBO1_RELEASES.values()} == {"FIBO", "Fibo-1.5", "Fibo-lite", "Fibo-Edit", "Fibo-Edit-1.5-base", "Fibo-Edit-1.5-turbo"}
    assert all(len(fp) == 16 and int(fp, 16) >= 0 and variant in FIBO1_VARIANTS for fp, (_, variant) in FIBO1_RELEASES.items())


def test_a_renamed_release_routes_by_its_fingerprint(tmp_path, monkeypatch):
    from huggingface_guess import model_list

    from backend.loader import split_state_dict
    from backend.nn import fibo1

    sd = _tiny_bf16_dit()
    monkeypatch.setitem(fibo1.FIBO1_RELEASES, fibo1.fibo1_fingerprint(sd), ("Fibo-1.5", "1.5"))
    path = tmp_path / "checkpoint.safetensors"
    safetensors.torch.save_file(sd, str(path))
    _, guess = split_state_dict(str(path))
    assert isinstance(guess, model_list.Fibo1) and guess.fibo1_variant == "1.5"


def _edit_folder(root, *, pipeline: str, name: str | None = None):
    folder = root
    (folder / "transformer").mkdir(parents=True)
    index = {"_class_name": pipeline, "transformer": ["diffusers", "BriaFiboTransformer2DModel"]}
    if name:
        index["_name_or_path"] = name
    (folder / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    (folder / "transformer" / "config.json").write_text(json.dumps({"_class_name": "BriaFiboTransformer2DModel"}), encoding="utf-8")
    safetensors.torch.save_file({k: v.contiguous() for k, v in _reference_dit().state_dict().items()}, str(folder / "transformer" / "diffusion_pytorch_model.safetensors"))
    return folder


@pytest.mark.parametrize(("pipeline", "name", "variant"), [("BriaFiboEditPipeline", "briaai/Fibo-Edit-1.5-turbo", "edit-turbo"), ("BriaFiboEditPipeline", None, "edit"), ("BriaFiboPipeline", "briaai/Fibo-lite", "lite")])
def test_diffusers_folders_route_with_their_variant(tmp_path, pipeline, name, variant):
    from huggingface_guess import model_list

    from backend.loader import split_state_dict
    from backend.nn.dit_registry import is_diffusers_checkpoint_dir

    folder = _edit_folder(tmp_path / "model", pipeline=pipeline, name=name)
    assert is_diffusers_checkpoint_dir(folder)
    state_dicts, guess = split_state_dict(str(folder))
    assert isinstance(guess, model_list.Fibo1) and guess.fibo1_variant == variant
    assert "caption_projection.0.linear.weight" in state_dicts["transformer"]


@pytest.mark.parametrize(("filename", "variant"), [("Fibo-Edit-1.5-turbo.safetensors", "edit-turbo"), ("FIBO-1.5.safetensors", "1.5"), ("FIBO-1.0.safetensors", "base"), ("Fibo-Edit-1.5-base.safetensors", "edit")])
def test_single_files_route_with_their_variant(tmp_path, filename, variant):
    from huggingface_guess import model_list

    from backend.loader import split_state_dict

    path = tmp_path / filename
    safetensors.torch.save_file({k: v.to(torch.bfloat16).contiguous() for k, v in _reference_dit().state_dict().items()}, str(path))
    state_dicts, guess = split_state_dict(str(path))
    assert isinstance(guess, model_list.Fibo1) and guess.fibo1_variant == variant
    result = _native_dit({k: v.float() for k, v in state_dicts["transformer"].items()}).state_dict()
    assert result.keys() == state_dicts["transformer"].keys()


# endregion

# region the engine


def _engine(monkeypatch, variant: str, *, do_reference: bool = True):
    from backend import memory_management
    from backend.args import dynamic_args
    from backend.diffusion_engine import fibo1 as engine_mod

    monkeypatch.setattr(engine_mod, "opts", SimpleNamespace(fibo1_do_reference=do_reference, reference_max_side=1024))
    monkeypatch.setattr(memory_management, "load_model_gpu", lambda *a, **k: None)
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    monkeypatch.setattr(dynamic_args, "is_referencing", False)
    engine = engine_mod.Fibo1.__new__(engine_mod.Fibo1)
    engine.ini_latent, engine.ref_latents, engine.edit_mask = None, [], None
    engine.fibo1_variant = variant
    engine.is_fibo_edit = variant in ("edit", "edit-turbo")
    engine.is_fibo_distilled = variant in ("1.5", "lite", "edit-turbo")
    engine.forge_objects = SimpleNamespace(clip=SimpleNamespace(patcher=None))
    engine.text_processing_engine = lambda prompt: ["cond"]
    encoded: list[torch.Tensor] = []

    def encode(x):
        encoded.append(x.clone())
        return torch.full((x.shape[0], 48, x.shape[-2] // 16, x.shape[-1] // 16), float(len(encoded)))

    engine._encode_first_stage = encode
    monkeypatch.setattr(engine_mod.ForgeDiffusionEngine, "encode_first_stage", lambda self, x, multiple=-1: encode(x))
    return engine, encoded, dynamic_args


def test_edit_engine_encodes_the_image_to_edit_and_hands_it_to_the_dit(monkeypatch):
    engine, encoded, dynamic_args = _engine(monkeypatch, "edit-turbo")
    image = torch.rand(1, 3, 1536, 1024) * 2 - 1  # larger than 1024^2: the reference is scaled down, the init latent is not
    mask = torch.zeros(1536, 1024)
    mask[:200, :200] = 1.0
    engine.set_edit_mask(mask)
    samples = engine.encode_first_stage(image)
    assert samples.shape == (1, 48, 96, 64)
    assert len(encoded) == 2 and encoded[1].shape[-2:] == (fibo1_reference_size(1024, 1536)[1], fibo1_reference_size(1024, 1536)[0])
    assert engine.edit_mask is None and encoded[1][0, :, :20, :20].sub(128 / 255 * 2 - 1).abs().max() < 1e-3  # painted gray
    assert engine.ini_latent is not None and engine.ini_latent.shape[-2:] == (encoded[1].shape[-2] // 16, encoded[1].shape[-1] // 16)

    # ImageStitch: a second image, no mask
    monkeypatch.setattr(dynamic_args, "is_referencing", True)
    assert engine.encode_first_stage(torch.rand(1, 3, 256, 384) * 2 - 1) is None
    monkeypatch.setattr(dynamic_args, "is_referencing", False)

    neg = SimpleNamespace(is_negative_prompt=True)
    pos = SimpleNamespace(is_negative_prompt=False)
    first = engine.ini_latent
    engine.get_learned_conditioning(pos)
    assert len(dynamic_args.ref_latents) == 2 and dynamic_args.ref_latents[0] is first and dynamic_args.ref_latents[1].shape[-2:] == (16, 24)
    assert engine.ini_latent is None  # consumed: the result starts from noise, not from this latent
    engine.get_learned_conditioning(neg)
    assert len(dynamic_args.ref_latents) == 2  # the negative pass sees them too


@pytest.mark.parametrize(("variant", "do_reference"), [("base", True), ("lite", True), ("edit", False)])
def test_text_to_image_variants_and_the_option_off_run_plain_img2img(monkeypatch, variant, do_reference):
    engine, encoded, dynamic_args = _engine(monkeypatch, variant, do_reference=do_reference)
    dynamic_args.ref_latents = [torch.zeros(1, 48, 2, 2)]  # left over from an edit model
    engine.set_edit_mask(torch.ones(64, 64))
    samples = engine.encode_first_stage(torch.rand(1, 3, 64, 64) * 2 - 1)
    assert samples.shape == (1, 48, 4, 4) and len(encoded) == 1 and engine.ini_latent is None
    assert engine.edit_mask is None  # an unused mask never reaches a later generation
    engine.get_learned_conditioning(SimpleNamespace(is_negative_prompt=False))
    assert dynamic_args.ref_latents == []


# endregion

# region workflow advice


def _advice(variant: str, *, steps: int, cfg: float, prompt: str = "", init: bool = False, strength: float = 1.0, do_reference: bool = True, refs: int = 0, max_refs: int | None = None):
    from backend.nn.dit_capabilities_ext import _fibo1_structured_advice

    sd_model = SimpleNamespace(is_fibo1_engine=True, fibo1_variant=variant, ref_latents=[torch.zeros(1)] * refs, ini_latent=None)
    if max_refs is not None:
        sd_model.fibo1_max_references = max_refs
    p = SimpleNamespace(sd_model=sd_model, steps=steps, cfg_scale=cfg, prompt=prompt, init_images=["img"] if init else None, denoising_strength=strength)
    return {item.code: item for item in _fibo1_structured_advice(p, opts=SimpleNamespace(fibo1_do_reference=do_reference))}


EDIT_PROMPT = json.dumps({"short_description": "a cat on a branch", "edit_instruction": "turn the owl into a cat"})


def test_workflow_advice_per_variant():
    assert _advice("edit-turbo", steps=30, cfg=5.0, prompt=EDIT_PROMPT, init=True)["fibo1.turbo_mismatch"].patch == {"sampler.steps": {"value": 4}, "cfg_scale": {"value": 1.0}}
    assert not _advice("edit-turbo", steps=4, cfg=1.0, prompt=EDIT_PROMPT, init=True)
    assert _advice("lite", steps=30, cfg=5.0)["fibo1.lite_mismatch"].patch["sampler.steps"] == {"value": 8}
    assert not _advice("lite", steps=8, cfg=1.0)
    # FIBO 1.5 is DMD-distilled (model card: 6 steps, guidance 1): 30 steps / CFG 5 over-cooks it
    assert _advice("1.5", steps=30, cfg=5.0)["fibo1.v15_mismatch"].patch == {"sampler.steps": {"value": 6}, "cfg_scale": {"value": 1.0}}
    assert not _advice("1.5", steps=6, cfg=1.0)
    assert _advice("base", steps=8, cfg=1.0)["fibo1.low_steps"].patch == {"sampler.steps": {"value": 30}, "cfg_scale": {"value": 5.0}}
    assert "fibo1.low_steps" in _advice("edit", steps=4, cfg=1.0, prompt=EDIT_PROMPT, init=True)
    assert not _advice("base", steps=30, cfg=5.0, init=True, strength=0.5)  # plain img2img: no edit advice

    edit = _advice("edit", steps=30, cfg=5.0, prompt="make it snow", init=True, strength=0.6)
    assert edit["fibo1.denoise"].patch == {"denoising_strength": {"value": 1.0}}
    assert "edit_instruction" in edit["fibo1.info"].message
    assert _advice("edit", steps=30, cfg=5.0, prompt=EDIT_PROMPT, init=True, do_reference=False)["fibo1.ref_disabled"].patch == {"__options__": {"fibo1_do_reference": True}}


@pytest.mark.parametrize(
    ("path", "metadata", "expected"),
    [
        ("/m/Fibo-Edit", {"fibo1_pipeline": "BriaFiboEditPipeline", "fibo1_name_or_path": "briaai/fibo-edit-dev-1024-137k"}, 1),
        ("/m/somefolder", {"fibo1_pipeline": "BriaFiboEditPipeline", "fibo1_name_or_path": "briaai/Fibo-Edit-1.5-base"}, FIBO1_MAX_REFERENCES),
        ("/m/Fibo-Edit-1.5-turbo.safetensors", {}, FIBO1_MAX_REFERENCES),
        ("/m/fibo_edit_bf16.safetensors", {}, 1),
    ],
)
def test_fibo_edit_10_takes_one_image_by_name(path, metadata, expected):
    from backend.nn.fibo1 import fibo1_max_references

    assert fibo1_max_references(path, metadata) == expected


def test_fibo_edit_10_takes_one_image_by_fingerprint(monkeypatch):
    """On real weights Fibo-Edit 1.0 gives the same image with or without a second one, and
    Fibo-Edit 1.5 base puts the second image's object in: the weights decide, not the name."""

    from backend.nn import fibo1

    sd = _tiny_bf16_dit()
    fp = fibo1.fibo1_fingerprint(sd)
    monkeypatch.setitem(fibo1.FIBO1_RELEASES, fp, ("Fibo-Edit", "edit"))
    assert fibo1.fibo1_max_references("/m/Fibo-Edit-1.5-renamed", {}, sd) == 1
    monkeypatch.setitem(fibo1.FIBO1_RELEASES, fp, ("Fibo-Edit-1.5-base", "edit"))
    assert fibo1.fibo1_max_references("/m/Fibo-Edit", {}, sd) == FIBO1_MAX_REFERENCES


def test_fibo_edit_10_engine_passes_one_image_and_says_so(monkeypatch):
    engine, _, _ = _engine(monkeypatch, "edit")
    engine.ini_latent = torch.zeros(1, 48, 2, 2)
    engine.ref_latents = [torch.ones(1, 48, 2, 2), torch.ones(1, 48, 2, 2)]
    assert len(engine.references()) == 3
    engine.fibo1_max_references = 1
    refs = engine.references()
    assert len(refs) == 1 and refs[0] is engine.ini_latent  # the image to edit, not a reference
    advice = _advice("edit", steps=30, cfg=5.0, prompt=EDIT_PROMPT, init=True, refs=2, max_refs=1)
    assert advice["fibo1.edit10_one_image"].severity == "warning"
    assert "fibo1.edit10_one_image" not in _advice("edit", steps=30, cfg=5.0, prompt=EDIT_PROMPT, init=True, refs=2, max_refs=4)


def test_capability_takes_references():
    from backend.nn.dit_registry import get_dit_capability
    from remi.testing import extended_dit_capabilities

    with extended_dit_capabilities():
        cap = get_dit_capability("fibo1")
        assert cap.max_references == FIBO1_MAX_REFERENCES and "multi_reference" in cap.capabilities
        assert cap.workflow_advice is not None


# endregion

# region LoRA (diffusers / PEFT names, as Bria's trainers and ``save_lora_weights`` write them)


@torch.inference_mode()
@pytest.mark.parametrize("style", ["peft", "diffusers_bare", "kohya", "comfy"])
def test_lora_in_diffusers_naming_changes_exactly_its_targets(style):
    from backend.patcher.lora import merge_lora_to_weight
    from modules_forge.packages.comfy.lora import load_lora, model_lora_keys_unet

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = _native_dit(_reference_dit().state_dict())
            self.diffusion_model.config = {}  # the loader's unet config
            self.config = SimpleNamespace(huggingface_repo="briaai/FIBO")

    model = FakeModel()
    targets = ["transformer_blocks.0.attn.to_q", "transformer_blocks.1.attn.to_out.0", "transformer_blocks.0.attn.add_k_proj", "transformer_blocks.1.ff_context.net.2", "single_transformer_blocks.2.proj_mlp", "single_transformer_blocks.0.attn.to_v", "single_transformer_blocks.1.proj_out", "caption_projection.3.linear", "x_embedder"]
    sd = model.state_dict()
    torch.manual_seed(5)
    lora, expected = {}, {}
    for t in targets:
        out_f, in_f = sd[f"diffusion_model.{t}.weight"].shape
        down, up = torch.randn(2, in_f), torch.randn(out_f, 2)
        if style == "peft":
            lora[f"transformer.{t}.lora_A.weight"], lora[f"transformer.{t}.lora_B.weight"] = down, up
        elif style == "diffusers_bare":
            lora[f"{t}.lora_A.weight"], lora[f"{t}.lora_B.weight"] = down, up
        elif style == "kohya":
            flat = t.replace(".", "_")
            lora[f"lora_unet_{flat}.lora_down.weight"], lora[f"lora_unet_{flat}.lora_up.weight"] = down, up
            lora[f"lora_unet_{flat}.alpha"] = torch.tensor(1.0)  # scale alpha / rank = 0.5
        else:
            lora[f"diffusion_model.{t}.lora_A.weight"], lora[f"diffusion_model.{t}.lora_B.weight"] = down, up
        expected[f"diffusion_model.{t}.weight"] = (up @ down) * (0.5 if style == "kohya" else 1.0)

    key_map = model_lora_keys_unet(model, {})
    patches, remaining = load_lora(lora, key_map)
    assert remaining == {} and set(patches) == set(expected)
    for key, weight in sd.items():
        if not key.endswith(".weight"):
            continue
        merged = merge_lora_to_weight([(0.8, patches[key], 1.0, None, None)], weight.clone(), key) if key in patches else weight
        if key in expected:
            torch.testing.assert_close(merged, weight + 0.8 * expected[key], atol=1e-5, rtol=1e-5)
        else:
            assert torch.equal(merged, weight)


def test_fibo2_lora_keys_are_left_to_fibo2():
    """The FIBO v1 key map is chosen by the DiT (``is_fibo1``), not by a "fibo" in the repo name."""
    from modules_forge.packages.comfy.lora import model_lora_keys_unet

    class Fibo2Like(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = torch.nn.Module()
            self.diffusion_model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
            self.diffusion_model.config = {}
            self.config = SimpleNamespace(huggingface_repo="briaai/Fibo-2.0-dev")

    assert "transformer.layers.0" not in model_lora_keys_unet(Fibo2Like(), {})


# endregion


# region a single file with its text encoder and VAE as additional modules


@pytest.mark.parametrize("te_prefix", ["model.", ""])
def test_single_file_takes_smollm3_and_the_wan_vae_as_additional_modules(tmp_path, te_prefix):
    from diffusers import AutoencoderKLWan
    from huggingface_guess import model_list
    from transformers import SmolLM3Config, SmolLM3Model

    from backend.loader import split_state_dict

    dit = tmp_path / "Fibo-Edit-1.5-base.safetensors"
    safetensors.torch.save_file({k: v.contiguous() for k, v in _reference_dit().state_dict().items()}, str(dit))
    torch.manual_seed(0)
    te = SmolLM3Model(SmolLM3Config(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2))
    te_file = tmp_path / "smollm3_3b.safetensors"
    safetensors.torch.save_file({f"{te_prefix}{k}": v.contiguous() for k, v in te.state_dict().items()}, str(te_file))
    vae = AutoencoderKLWan(base_dim=32, decoder_base_dim=48, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temperal_downsample=[False, True, True], in_channels=12, out_channels=12, is_residual=True, patch_size=2, scale_factor_spatial=16, scale_factor_temporal=4)
    vae_file = tmp_path / "wan2.2_vae.safetensors"
    safetensors.torch.save_file({k: v.contiguous() for k, v in vae.state_dict().items()}, str(vae_file))

    state_dicts, guess = split_state_dict(str(dit), additional_state_dicts=[str(te_file), str(vae_file)])
    assert isinstance(guess, model_list.Fibo1) and guess.fibo1_variant == "edit"
    assert guess.clip_target == {"smollm3_3b.transformer": "text_encoder"}
    assert "model.layers.0.self_attn.q_proj.weight" in state_dicts["text_encoder"] and len(state_dicts["text_encoder"]) == len(te.state_dict())
    assert "decoder.head.2.weight" in state_dicts["vae"] and "encoder.conv1.weight" in state_dicts["vae"]


# endregion
