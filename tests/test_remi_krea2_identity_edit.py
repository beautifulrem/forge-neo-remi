"""Krea 2 Identity Edit / General Edit (conradlocke/krea2-identity-edit, run with the
comfyui-krea2edit v2 nodes): the LoRA layouts, the reference fit, placement and boost, the
engine's per-target reference sets, infotext and the workflow advice."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from einops import rearrange

from backend.args import dynamic_args
from backend.nn import krea2_edit

SUBS = ("attn.wq", "attn.wk", "attn.wv", "attn.gate", "attn.wo", "mlp.gate", "mlp.up", "mlp.down")


def _tiny_dit(layers: int = 2, seed: int = 0):
    from backend.nn.krea import SingleStreamDiT

    gen = torch.Generator().manual_seed(seed)
    dit = SingleStreamDiT(features=128, tdim=32, txtdim=64, heads=2, kvheads=2, multiplier=2, layers=layers, patch=2, channels=16, txtlayers=12, txtheads=2, txtkvheads=2).eval()
    dit.load_state_dict({k: torch.randn(v.shape, generator=gen) * 0.05 for k, v in dit.state_dict().items()})
    return dit


def _release_lora_keys(alpha: bool) -> list[str]:
    """The key set of krea2_identity_edit_v2*.safetensors (768 keys, with .alpha) and
    krea2_identity_edit_v1_2.safetensors (512 keys) as their safetensors headers list them."""

    modules = [f"blocks.{i}" for i in range(28)] + [f"txtfusion.{s}.{i}" for s in ("layerwise_blocks", "refiner_blocks") for i in range(2)]
    keys = []
    for m in modules:
        for s in SUBS:
            base = f"diffusion_model.{m}.{s}"
            keys += [f"{base}.lora_A.weight", f"{base}.lora_B.weight"] + ([f"{base}.alpha"] if alpha else [])
    return keys


@pytest.fixture(autouse=True)
def _clean():
    krea2_edit.clear_fitted()
    yield
    krea2_edit.clear_fitted()


@pytest.fixture
def edit_opts(monkeypatch):
    from modules import shared

    values = SimpleNamespace(reference_max_side=1024, krea2_do_reference=True, krea2_ref_boost=1.0, krea2_ref_boost_first=1.0, krea2_ref_position="aligned", krea2_ref_position_first="aligned", krea2_ref_fit="fit", krea2_grounding_px=768)
    monkeypatch.setattr(shared, "opts", values)
    return values


@pytest.mark.parametrize(("alpha", "count"), [(True, 768), (False, 512)])
def test_release_lora_layouts_map_onto_every_targeted_weight(alpha, count):
    from modules_forge.packages.comfy.lora import load_lora, model_lora_keys_unet

    dit = _tiny_dit(layers=28)
    dit.config = {"layers": 28}
    weights = {f"diffusion_model.{k}" for k in dit.state_dict()}
    model = SimpleNamespace(diffusion_model=dit, config=SimpleNamespace(huggingface_repo="krea/Krea-2-Raw"), state_dict=lambda: {f"diffusion_model.{k}": v for k, v in dit.state_dict().items()})
    keys = _release_lora_keys(alpha)
    assert len(keys) == count
    lora = {k: (torch.tensor(4.0) if k.endswith(".alpha") else torch.zeros(4, 4)) for k in keys}
    patches, rem = load_lora(lora, model_lora_keys_unet(model, {}))
    assert rem == {}
    assert len(patches) == count // (3 if alpha else 2) == 32 * 8
    assert set(patches) <= weights


def test_settings_read_the_options_and_fall_back_to_the_node_defaults():
    s = krea2_edit.settings_from({"krea2_ref_boost": "2.5", "krea2_ref_boost_first": float("nan"), "krea2_ref_position": "beside (right of target)", "krea2_ref_position_first": "bag", "krea2_ref_fit": "crop (legacy)", "krea2_grounding_px": -5})
    assert s == krea2_edit.EditSettings(2.5, 1.0, "beside", "bag of features", "crop", 0)
    assert krea2_edit.settings_from(None) == krea2_edit.settings_from({}) == krea2_edit.EditSettings()
    assert krea2_edit.settings_from({"krea2_ref_boost": 1e9}).boost_last == krea2_edit.MAX_BOOST
    assert s.boosts(3) == [1.0, 1.0, 2.5] and s.positions(2) == ["bag of features", "beside"] and s.boosts(0) == []
    assert s.infotext(1) == {"Krea2 ref fit": "crop", "Krea2 grounding px": 0, "Krea2 ref boost": 2.5, "Krea2 ref position": "beside"}
    assert s.infotext(2)["Krea2 ref position first"] == "bag of features" and "Krea2 ref boost first" not in s.infotext(2)
    assert krea2_edit.EditSettings().infotext(2) == {"Krea2 ref fit": "fit", "Krea2 grounding px": 768}


def test_cache_token_only_for_krea2(monkeypatch, edit_opts):
    monkeypatch.setattr(dynamic_args, "krea2", False)
    assert krea2_edit.cache_token() is None
    monkeypatch.setattr(dynamic_args, "krea2", True)
    token = krea2_edit.cache_token()
    edit_opts.krea2_ref_boost = 2.0
    assert krea2_edit.cache_token() != token


def test_fit_geometry_matches_the_nodes():
    img = torch.rand(1, 3, 600, 400)
    # crop: centre-crop to the target's aspect ratio, exact target size
    assert krea2_edit.fit_pixels(img, 512, 512, "crop").shape[-2:] == (512, 512)
    # fit, aspect ratios far apart: inside the target on a /16 grid, never larger, no squash
    fitted = krea2_edit.fit_pixels(img, 512, 1024, "fit")
    assert fitted.shape[-2:] == (512, 336)
    assert fitted.shape[-2] % 16 == 0 and fitted.shape[-1] % 16 == 0
    # fit, aspect ratios within 8%: fills the target exactly
    assert krea2_edit.fit_pixels(torch.rand(1, 3, 1000, 1030), 1024, 1024, "fit").shape[-2:] == (1024, 1024)
    assert float(fitted.min()) >= 0.0 and float(fitted.max()) <= 1.0
    # grounding: longest side capped, never upscaled
    assert krea2_edit.grounding_resize(img, 300).shape[-2:] == (300, 200)
    assert krea2_edit.grounding_resize(img, 768) is img and krea2_edit.grounding_resize(img, 0) is img


def test_positions_and_bias():
    ids = krea2_edit.ref_position_ids(2, [(4, 6), (2, 2)], (4, 8), ["aligned", "beside"], centred=True, device="cpu")
    assert ids[0].shape == (2, 24, 3) and ids[1].shape == (2, 4, 3)
    assert ids[0][0, 0].tolist() == [1.0, 0.0, 1.0]  # (4, 6) centred in (4, 8): w offset 1
    assert ids[1][0, :, 0].unique().tolist() == [2.0]
    assert ids[1][0, :, 2].min().item() == 8.0  # right of the canvas
    assert ids[1][0, 0, 1].item() == 1.0  # (2, 2) centred vertically in 4
    bag = krea2_edit.ref_position_ids(1, [(2, 2)], (4, 8), ["bag of features"], centred=False, device="cpu")[0]
    assert bag[0, :, 1].unique().tolist() == [1.5] and bag[0, :, 2].unique().tolist() == [3.5]

    assert krea2_edit.ref_attn_bias([1.0, 1.0], 3, [4, 2], 5, "cpu", torch.float32) is None
    bias = krea2_edit.ref_attn_bias([1.0, 2.0], 3, [4, 2], 5, "cpu", torch.float32)
    assert bias.shape == (1, 1, 14, 14)
    assert torch.all(bias[0, 0, 9:, 7:9] == math.log(2.0))
    assert bias[0, 0, :9].abs().sum() == 0 and bias[0, 0, 9:, :7].abs().sum() == 0 and bias[0, 0, 9:, 9:].abs().sum() == 0


def _node_forward(m, x, timesteps, context, srcs, *, boosts, positions, centred):
    """comfyui-krea2edit v2 ``krea2_edit_forward`` (fit / pixel path) on Remi's submodules."""

    patch = m.patch
    x = x.squeeze(2)
    bs, _c, H, W = x.shape
    h_, w_ = H // patch, W // patch
    grids = [(s.shape[-2] // patch, s.shape[-1] // patch) for s in srcs]
    tgt = m.first(rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch))
    refs = [m.first(rearrange(s.expand(bs, -1, -1, -1), "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)) for s in srcs]
    from backend.nn.flux import timestep_embedding

    t = m.tmlp(timestep_embedding(timesteps, m.tdim).unsqueeze(1).to(tgt.dtype))
    tvec = m.tproj(t)
    ctx = m.txtmlp(m.txtfusion(context, mask=None))
    combined = torch.cat([ctx, *refs, tgt], dim=1)
    ids = []
    x0 = float(w_)
    for i, ((gh, gw), mode) in enumerate(zip(grids, positions, strict=False)):
        oh, ow = ((h_ - gh) / 2, (w_ - gw) / 2) if centred else (0.0, 0.0)
        r = torch.zeros(gh, gw, 3)
        r[..., 0] = i + 1
        r[..., 1] = (torch.arange(gh, dtype=torch.float32) + oh)[:, None]
        r[..., 2] = (torch.arange(gw, dtype=torch.float32) + ow)[None, :]
        if mode == "beside":
            r[..., 2] = r[..., 2] - r[..., 2].min() + x0
            x0 = float(r[..., 2].max()) + 1.0
        ids.append(r.reshape(1, -1, 3).repeat(bs, 1, 1))
    tg = torch.zeros(h_, w_, 3)
    tg[..., 1] = torch.arange(h_, dtype=torch.float32)[:, None]
    tg[..., 2] = torch.arange(w_, dtype=torch.float32)[None, :]
    pos = torch.cat([torch.zeros(bs, ctx.shape[1], 3), *ids, tg.reshape(1, -1, 3).repeat(bs, 1, 1)], dim=1)
    freqs = m.pe_embedder(pos)
    L = combined.shape[1]
    rows0 = ctx.shape[1] + sum(r.shape[1] for r in refs)
    bias = torch.zeros(1, 1, L, L)
    off = ctx.shape[1]
    for b, r in zip(boosts, refs, strict=False):
        if b != 1.0:
            bias[:, :, rows0:, off : off + r.shape[1]] = math.log(b)
        off += r.shape[1]
    for block in m.blocks:
        combined = block(combined, tvec, freqs, bias)
    out = m.last(combined, t)[:, rows0:]
    return rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h_, w=w_, ph=patch, pw=patch, c=m.channels).unsqueeze(2)


@pytest.mark.parametrize("boosts,positions", [((1.0, 1.0), ("aligned", "aligned")), ((3.0, 2.0), ("aligned", "beside")), ((1.0, 0.5), ("beside", "beside"))])
def test_forward_matches_the_v2_nodes(monkeypatch, edit_opts, boosts, positions):
    dit = _tiny_dit(layers=2)
    edit_opts.krea2_ref_boost_first, edit_opts.krea2_ref_boost = boosts
    edit_opts.krea2_ref_position_first, edit_opts.krea2_ref_position = positions
    scene = torch.randn(1, 16, 8, 12)  # the target's size
    person = torch.randn(1, 16, 8, 6)  # fitted inside it: centred
    monkeypatch.setattr(dynamic_args, "ref_latents", [scene, person])
    krea2_edit.remember_fitted("k", (8, 12), [scene, person])
    x = torch.randn(2, 16, 1, 8, 12)
    ts = torch.tensor([0.7, 0.7])
    ctx = torch.randn(2, 5, 12, 64)
    with torch.inference_mode():
        ours = dit(x, ts, ctx)
        node = _node_forward(dit, x, ts, ctx, [scene, person], boosts=boosts, positions=positions, centred=True)
    assert torch.isfinite(ours).all()
    torch.testing.assert_close(ours, node, rtol=1e-4, atol=1e-5)


def test_boost_and_placement_change_the_output_and_unfitted_refs_resize(monkeypatch, edit_opts):
    dit = _tiny_dit(layers=2)
    ref = torch.randn(1, 16, 8, 8)
    monkeypatch.setattr(dynamic_args, "ref_latents", [ref])
    x = torch.randn(1, 16, 1, 8, 8)
    ts, ctx = torch.tensor([0.5]), torch.randn(1, 4, 12, 64)
    with torch.inference_mode():
        base = dit(x, ts, ctx)
        edit_opts.krea2_ref_boost = 2.0
        boosted = dit(x, ts, ctx)
        edit_opts.krea2_ref_boost, edit_opts.krea2_ref_position = 1.0, "beside"
        beside = dit(x, ts, ctx)
        edit_opts.krea2_ref_position = "aligned"
        again = dit(x, ts, ctx)
        # a reference set not fitted to this size (another size's, a Hires. fix pass): resized in latent space
        big = torch.randn(1, 16, 16, 16)
        monkeypatch.setattr(dynamic_args, "ref_latents", [big])
        krea2_edit.remember_fitted("k", (16, 16), [big])
        assert krea2_edit.fitted_for([big], (8, 8)) is None
        resized = dit(x, ts, ctx)
    assert (boosted - base).abs().max() > 1e-4 and (beside - base).abs().max() > 1e-4
    torch.testing.assert_close(again, base, rtol=0, atol=0)
    assert resized.shape == x.shape and torch.isfinite(resized).all()


def test_fitted_sets_follow_the_references_in_use():
    a, b, c = torch.zeros(1, 16, 4, 4), torch.zeros(1, 16, 8, 8), torch.zeros(1, 16, 4, 4)
    krea2_edit.remember_fitted("key", (4, 4), [a])
    krea2_edit.remember_fitted("key", (8, 8), [b])
    assert krea2_edit.fitted_for([b], (4, 4))[0] is a  # the Hires. fix set in use, the base pass samples
    assert krea2_edit.fitted_for([b], (8, 8))[0] is b
    assert krea2_edit.fitted_for([c], (4, 4)) is None  # not a remembered set
    assert krea2_edit.fitted_for([b], (6, 6)) is None
    krea2_edit.remember_fitted("other", (4, 4), [c])
    assert krea2_edit.fitted_for([b], (8, 8)) is None  # new references: the old sets are gone
    krea2_edit.clear_fitted()
    assert krea2_edit.fitted_for([c], (4, 4)) is None


def test_engine_fits_references_per_target_and_writes_the_infotext(monkeypatch, edit_opts):
    import backend.diffusion_engine.krea as krea_engine_mod
    from backend import memory_management
    from backend.diffusion_engine.krea import Krea2
    from modules.prompt_parser import SdConditioning

    monkeypatch.setattr(krea_engine_mod, "opts", edit_opts)
    monkeypatch.setattr(memory_management, "load_model_gpu", lambda *_a, **_kw: None)
    monkeypatch.setattr(dynamic_args, "last_extra_generation_params", {})
    encoded: list[tuple[int, ...]] = []
    seen_vision: list[tuple[int, ...]] = []

    class _VAE:
        first_stage_model = SimpleNamespace(process_in=lambda t: t)

        def encode(self, img):  # B, H, W, C -> B, 16, 1, H/8, W/8
            encoded.append(tuple(img.shape))
            return torch.zeros(img.shape[0], 16, 1, img.shape[1] // 8, img.shape[2] // 8)

    engine = Krea2.__new__(Krea2)
    engine.forge_objects = SimpleNamespace(clip=SimpleNamespace(patcher=None), vae=_VAE())
    engine.ref_latents = [torch.rand(1, 600, 400, 3)]
    engine.ini_latent = torch.rand(1, 512, 768, 3)
    engine._vision_cache = None
    engine.text_processing_engine_qwen = lambda prompt, images=None: (seen_vision.extend(tuple(i.shape) for i in images), [torch.zeros(4, 12, 64)])[1]

    engine.get_learned_conditioning(SdConditioning([""], is_negative_prompt=True, width=768, height=512))
    engine.get_learned_conditioning(SdConditioning(["put her on the beach"], width=768, height=512))
    # scene (the img2img image) fills the target; the portrait fits inside it on a /16 grid
    assert encoded == [(1, 512, 768, 3), (1, 512, 336, 3)]
    assert [r.shape[-2:] for r in dynamic_args.ref_latents] == [(64, 96), (64, 42)]
    # Qwen3-VL sees each reference with its longest side capped at 768 (never upscaled)
    assert seen_vision[:2] == [(1, 512, 768, 3), (1, 600, 400, 3)]
    assert dynamic_args.last_extra_generation_params == {"Krea2 ref fit": "fit", "Krea2 grounding px": 768}

    # txt2img + Hires. fix with ImageStitch references: the base and the 1.5x pass encode their
    # conditioning before either samples; each pass then finds the set fitted to its size
    engine.ref_latents = [torch.rand(1, 512, 768, 3), torch.rand(1, 600, 400, 3)]
    engine.get_learned_conditioning(SdConditioning(["put her on the beach"], width=768, height=512))
    engine.get_learned_conditioning(SdConditioning(["put her on the beach"], width=1152, height=768))
    assert [r.shape[-2:] for r in krea2_edit.fitted_for(dynamic_args.ref_latents, (64, 96))] == [(64, 96), (64, 42)]
    assert [r.shape[-2:] for r in krea2_edit.fitted_for(dynamic_args.ref_latents, (96, 144))] == [(96, 144), (96, 64)]
    count = len(encoded)
    engine.get_learned_conditioning(SdConditioning(["again"], width=1152, height=768))
    assert len(encoded) == count  # cached for the same images, size and settings

    edit_opts.krea2_ref_fit, edit_opts.krea2_grounding_px = "crop", 256
    engine.get_learned_conditioning(SdConditioning(["again"], width=768, height=512))
    assert encoded[-2:] == [(1, 512, 768, 3), (1, 512, 768, 3)] and seen_vision[-1] == (1, 256, 171, 3)
    assert dynamic_args.last_extra_generation_params["Krea2 ref fit"] == "crop"

    engine.clear_references()
    assert dynamic_args.ref_latents == [] and krea2_edit.fitted_for([torch.zeros(1)], (1, 1)) is None


def test_workflow_advice_knows_the_identity_and_general_edit_loras():
    from backend.nn.dit_registry import _KREA2_EDIT_RE, _evaluate_krea2_advice

    for name in ("krea2_identity_edit_v2", "krea2_general_edit_v2_r64", "krea2_identity_edit_v1_2", "krea2_edit", "krea2edit"):
        assert _KREA2_EDIT_RE.search(name), name
    assert not _KREA2_EDIT_RE.search("krea2_darkbrush")

    def codes(lora, *, do_ref, has_refs, boost=1.0):
        opts = SimpleNamespace(krea2_do_reference=do_ref, krea2_ref_boost=boost)
        items = _evaluate_krea2_advice(ckpt_name="krea2_turbo_bf16", lora_names=[lora], steps=8, cfg=1.0, has_refs=has_refs, opts=opts)
        return {i.code: i for i in items}

    off = codes("krea2_identity_edit_v2", do_ref=False, has_refs=False)
    assert "krea2.edit_lora_ref_disabled" in off
    identity = codes("krea2_identity_edit_v2", do_ref=True, has_refs=True)["krea2.edit_v2_ref_boost"]
    assert identity.patch == {"__options__": {"krea2_ref_boost": 2.0}}
    assert codes("krea2_general_edit_v2_r128", do_ref=True, has_refs=True)["krea2.edit_v2_ref_boost"].patch == {"__options__": {"krea2_ref_boost": 4.0}}
    assert "krea2.edit_v2_ref_boost" not in codes("krea2_identity_edit_v2", do_ref=True, has_refs=True, boost=2.0)
    assert "krea2.edit_v2_ref_boost" not in codes("krea2_identity_edit_v1_2", do_ref=True, has_refs=True)
