"""FLUX.1 Tools (Remi): FLUX.1 Fill [dev] (inpaint / outpaint), FLUX.1 Depth / Canny [dev] and the
Depth / Canny LoRAs on FLUX.1 [dev]. Detection of the released layouts (img_in 384 / 128 / 64 inputs),
the concat-conditioning layout against literal ports of the references (black-forest-labs/flux
``prepare_fill`` / ``prepare_control``, ComfyUI ``Flux.concat_cond``), the BFL control-LoRA patches widening
``img_in`` (merged and on the fly), the sampler hook, the img2img / txt2img conditioning hooks and the advice."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from einops import rearrange

from backend import operations
from backend.args import dynamic_args

HIDDEN, CTX, VEC = 256, 64, 32  # 2 heads of 128 (axes 16 + 56 + 56)


@pytest.fixture(autouse=True)
def _clean_dynamic_args(monkeypatch):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    for flag in ("kontext", "edit", "qwen21", "nunchaku", "klein", "wan", "pid", "anima", "krea2", "moss", "flux3", "fibo", "zimage_omni"):
        monkeypatch.setattr(dynamic_args, flag, False)
    yield


def _config(in_channels=16, *, hidden=HIDDEN, ctx=CTX, depth=1, single=1):
    return {
        "in_channels": in_channels, "out_channels": 16, "vec_in_dim": VEC, "context_in_dim": ctx, "hidden_size": hidden, "mlp_ratio": 4.0, "num_heads": hidden // 128,
        "depth": depth, "depth_single_blocks": single, "axes_dim": [16, 56, 56], "theta": 10000, "patch_size": 2, "qkv_bias": True, "guidance_embed": True,
    }  # fmt: skip


def _tiny_dit(in_channels=16, *, seed=0, device="cpu", **kw):
    from backend.nn.flux import IntegratedFluxTransformer2DModel

    with operations.using_forge_operations(device=torch.device(device), dtype=torch.float32, manual_cast_enabled=True):
        dit = IntegratedFluxTransformer2DModel(**_config(in_channels, **kw)).eval()
    if device != "meta":
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in dit.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.05)
    return dit


def _bfl(sd):
    return {(k[: -len("weight")] + "scale" if k.endswith(("query_norm.weight", "key_norm.weight")) else k): v for k, v in sd.items()}


def _patcher(dit):
    from backend.modules.k_prediction import PredictionFlux
    from backend.patcher.unet import UnetPatcher

    cfg = _config(dit.in_channels // 4)
    dit.config = cfg
    dit.storage_dtype = dit.computation_dtype = torch.float32
    dit.load_device = dit.offload_device = dit.initial_device = torch.device("cpu")
    config = SimpleNamespace(huggingface_repo="black-forest-labs/FLUX.1-dev", memory_usage_factor=3.1, sampling_settings={}, unet_config=cfg)
    predictor = PredictionFlux(SimpleNamespace(sampling_settings={}))
    return UnetPatcher.from_model(model=dit, diffusers_scheduler=None, config=config, k_predictor=predictor)


# region detection


@pytest.mark.parametrize(("width", "in_channels", "inpaint"), [(64, 16, False), (128, 32, False), (384, 96, True)])
def test_released_layouts_are_flux1_dev_with_the_img_in_width(width, in_channels, inpaint):
    import huggingface_guess
    from huggingface_guess import model_list

    from backend.diffusion_engine.flux import Flux

    dit = _tiny_dit(width // 4, device="meta", hidden=3072, ctx=4096, depth=2, single=2)
    sd = _bfl(dit.state_dict())  # the BFL single file: no prefix, QK-norm "scale"
    assert sd["img_in.weight"].shape == (3072, width)
    from backend.loader import preprocess_state_dict

    guess = huggingface_guess.guess(preprocess_state_dict(sd))  # as _load_unet does
    assert type(guess) is model_list.Flux and guess.huggingface_repo == "black-forest-labs/FLUX.1-dev"
    assert guess.unet_config["in_channels"] == in_channels and guess.unet_config["out_channels"] == 16
    assert guess.inpaint_model() is inpaint  # only Fill takes the inpaint path
    assert model_list.Flux in Flux.matched_guesses


def test_other_flux_families_keep_no_inpaint_flag():
    from huggingface_guess import model_list

    for cls in (model_list.FluxSchnell, model_list.Flux2K4B, model_list.Flux2K9B, model_list.Flux2Dev, model_list.Chroma):
        assert cls({"in_channels": 128 if "2" in cls.__name__ else 64, "out_channels": 128 if "2" in cls.__name__ else 64}).inpaint_model() is False
    assert model_list.Flux({"in_channels": 16, "out_channels": 16}).inpaint_model() is False  # FLUX.1 [dev] / Kontext


# endregion

# region conditioning layout


def _reference_fill(image_latent, pixel_mask):
    """black-forest-labs/flux sampling.prepare_fill (after the AE): mask ``b c (h 8) (w 8) -> b (c 8 8) h w``,
    then image latent and mask concatenated on the channel axis."""
    mask = rearrange(pixel_mask, "b c (h ph) (w pw) -> b (c ph pw) h w", ph=8, pw=8)
    return torch.cat([image_latent, mask], dim=1)


def _comfy_fold(mask):
    """ComfyUI model_base.Flux.concat_cond's fold."""
    return mask.view(mask.shape[0], mask.shape[2] // 8, 8, mask.shape[3] // 8, 8).permute(0, 2, 4, 1, 3).reshape(mask.shape[0], -1, mask.shape[2] // 8, mask.shape[3] // 8)


def test_fill_conditioning_matches_the_bfl_and_comfy_layout():
    from backend.nn import flux_tools

    gen = torch.Generator().manual_seed(1)
    source = torch.rand(2, 3, 32, 48, generator=gen) * 2 - 1
    mask = (torch.rand(2, 1, 32, 48, generator=gen) > 0.5).float()
    masked = source * (1 - mask)  # inpainting_image_conditioning at mask weight 1
    seen = []

    def encode(x):
        seen.append(x)
        return x[:, :1].repeat(1, 16, 1, 1)[:, :, ::8, ::8] * 3  # any deterministic "VAE"

    latent = torch.zeros(2, 16, 4, 6)
    cond = flux_tools.fill_conditioning(encode, masked, mask, latent)
    assert cond.shape == (2, 80, 4, 6)
    assert torch.equal(seen[0], masked)
    assert torch.allclose(cond, _reference_fill(encode(masked), mask))
    assert torch.equal(flux_tools.fold_mask(mask, (4, 6)), _comfy_fold(mask))
    assert torch.equal(flux_tools._unfold_mask(flux_tools.fold_mask(mask, (4, 6))), mask)


def test_fill_conditioning_without_a_mask_fills_everything_and_repeats_to_the_batch():
    from backend.nn import flux_tools

    cond = flux_tools.fill_conditioning(lambda x: torch.full((1, 16, 2, 2), 0.5), torch.zeros(1, 3, 16, 16), None, torch.zeros(3, 16, 2, 2))
    assert cond.shape == (3, 80, 2, 2) and torch.all(cond[:, 16:] == 1) and torch.all(cond[:, :16] == 0.5)


def test_fit_condition_resizes_repeats_and_defaults_like_comfy():
    from backend.nn import flux_tools

    x = torch.zeros(2, 16, 8, 8)
    control = torch.randn(1, 16, 4, 4)
    fitted, defaulted = flux_tools.fit_condition(control, x, 16, lambda: None)
    assert fitted.shape == (2, 16, 8, 8) and not defaulted
    fill = torch.cat([torch.randn(1, 16, 4, 4), flux_tools.fold_mask(torch.ones(1, 1, 32, 32), (4, 4))], dim=1)
    fitted, _ = flux_tools.fit_condition(fill, x, 80, lambda: None)
    assert fitted.shape == (2, 80, 8, 8) and torch.allclose(fitted[:, 16:], torch.ones(2, 64, 8, 8))

    process_in = lambda z: (z - 0.1159) * 0.3611  # noqa: E731 - latent.Flux
    sd_cond = torch.zeros(2, 17, 8, 8)  # an SD-layout condition never reaches a FLUX.1 tool as is
    fitted, defaulted = flux_tools.fit_condition(sd_cond, x, 80, lambda: flux_tools.default_condition(x, 80, process_in))
    assert defaulted and fitted.shape == (2, 80, 8, 8)
    assert torch.allclose(fitted[:, :16], torch.full((2, 16, 8, 8), -0.1159 * 0.3611)) and torch.all(fitted[:, 16:] == 1)
    fitted, defaulted = flux_tools.fit_condition(None, x, 16, lambda: flux_tools.default_condition(x, 16, process_in))
    assert defaulted and fitted.shape == (2, 16, 8, 8)


# endregion

# region transformer, patcher and LoRA


def test_today_fill_without_the_concat_fails_and_with_it_runs():
    """At 7b4577fde nothing fed Fill's extra channels: img_in got 64 of its 384 inputs."""
    dit = _tiny_dit(96)
    x, ctx, y = torch.randn(1, 16, 8, 8), torch.randn(1, 5, CTX), torch.randn(1, VEC)
    t, g = torch.tensor([0.5]), torch.tensor([30.0])
    with pytest.raises(RuntimeError):
        dit(x, t, ctx, y=y, guidance=g)
    out = dit(torch.cat([x, torch.randn(1, 80, 8, 8)], dim=1), t, ctx, y=y, guidance=g)
    assert out.shape == (1, 16, 8, 8) and torch.isfinite(out).all()


def test_the_concat_changes_the_prediction_and_kmodel_appends_it():
    patcher = _patcher(_tiny_dit(32))
    kmodel = patcher.model
    x, ctx, y = torch.randn(1, 16, 8, 8), torch.randn(1, 5, CTX), torch.randn(1, VEC)
    sigma = torch.tensor([0.7])
    a = kmodel.apply_model(x, sigma, c_concat=torch.zeros(1, 16, 8, 8), c_crossattn=ctx, y=y, guidance=torch.tensor([10.0]))
    b = kmodel.apply_model(x, sigma, c_concat=torch.randn(1, 16, 8, 8), c_crossattn=ctx, y=y, guidance=torch.tensor([10.0]))
    assert a.shape == x.shape and not torch.allclose(a, b)
    from backend.nn import flux_tools

    assert flux_tools.extra_channels(patcher) == 16


def _bfl_control_lora(rank=4, seed=3):
    """The released FLUX.1-{Depth,Canny}-dev-lora layout: lora_A / lora_B (+ lora_B.bias) on BFL names,
    img_in.lora_A taking 128 inputs, and the QK-norm scales replaced outright."""
    gen = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=gen) * 0.05  # noqa: E731
    return {
        "img_in.lora_A.weight": r(rank, 128),
        "img_in.lora_B.weight": r(HIDDEN, rank),
        "img_in.lora_B.bias": r(HIDDEN),
        "double_blocks.0.img_attn.qkv.lora_A.weight": r(rank, HIDDEN),
        "double_blocks.0.img_attn.qkv.lora_B.weight": r(3 * HIDDEN, rank),
        "double_blocks.0.img_attn.qkv.lora_B.bias": r(3 * HIDDEN),
        "double_blocks.0.img_attn.norm.key_norm.scale": r(128) + 1,
        "single_blocks.0.norm.key_norm.scale": r(128) + 1,
        "single_blocks.0.norm.query_norm.scale": r(128) + 1,
    }


@pytest.mark.parametrize("online", [False, True])
def test_the_bfl_control_lora_widens_img_in_and_is_undone(online):
    from backend.nn import flux_tools
    from backend.patcher.lora import merge_lora_to_weight
    from modules_forge.packages.comfy.lora import load_lora, model_lora_keys_unet

    dit = _tiny_dit(16)
    patcher = _patcher(dit)
    base = dit.img_in.weight.detach().clone()
    base_bias = dit.img_in.bias.detach().clone()
    lora = _bfl_control_lora()
    patches, unmatched = load_lora(dict(lora), model_lora_keys_unet(patcher.model))
    assert not unmatched  # every key of the BFL LoRA lands, the QK-norm scales too
    assert "diffusion_model.img_in.weight" in patches and "diffusion_model.img_in.bias" in patches
    assert "diffusion_model.single_blocks.0.norm.key_norm.weight" in patches  # "set" patches for the scales
    assert flux_tools.extra_channels(patcher) == 0
    plain = patcher.clone()  # the next generation without the LoRA: shares the model and its backup
    patcher.add_patches(patches, 0.85, online_mode=online)
    assert flux_tools.extra_channels(patcher) == 16 and flux_tools.img_in_width(patcher) == 128

    expected = torch.nn.functional.pad(base, (0, 64)) + 0.85 * lora["img_in.lora_B.weight"] @ lora["img_in.lora_A.weight"]
    merged = merge_lora_to_weight(patcher.patches.get("diffusion_model.img_in.weight") or [w.patch[0] for w in patcher.weight_wrapper_patches["diffusion_model.img_in.weight"]], base.clone(), "img_in")
    assert merged.shape == (HIDDEN, 128) and torch.allclose(merged, expected, atol=1e-6)

    if online:  # GGUF / low VRAM: the stored img_in stays 64 wide, the widened weight is built per call
        patcher.patch_model()
        args = {"c_crossattn": torch.randn(1, 5, CTX), "y": torch.randn(1, VEC), "guidance": torch.tensor([10.0])}
        x, t = torch.randn(1, 16, 8, 8), torch.tensor([0.5])
        a = patcher.model.apply_model(x, t, c_concat=torch.randn(1, 16, 8, 8), **args)
        b = patcher.model.apply_model(x, t, c_concat=torch.randn(1, 16, 8, 8), **args)
        assert a.shape == (1, 16, 8, 8) and not torch.allclose(a, b)  # the control latent reaches img_in
        patcher.unpatch_model()
        assert torch.equal(dit.img_in.weight, base)
    else:
        patcher.patch_model()
        assert dit.img_in.weight.shape == (HIDDEN, 128)
        # the merged weight stays in the module until the next load unpatches it: a clone without the
        # LoRA still takes no control image, and the LoRA'd one still takes one
        assert flux_tools.extra_channels(plain) == 0 and flux_tools.extra_channels(patcher) == 16
        assert torch.allclose(dit.img_in.bias, base_bias + 0.85 * lora["img_in.lora_B.bias"], atol=1e-3)  # merged in the LoRA compute dtype
        assert torch.allclose(dit.single_blocks[0].norm.key_norm.weight, lora["single_blocks.0.norm.key_norm.scale"], atol=1e-2)
        out = patcher.model.apply_model(torch.randn(1, 16, 8, 8), torch.tensor([0.5]), c_concat=torch.randn(1, 16, 8, 8), c_crossattn=torch.randn(1, 5, CTX), y=torch.randn(1, VEC), guidance=torch.tensor([10.0]))
        assert out.shape == (1, 16, 8, 8)
        patcher.unpatch_model()
        assert dit.img_in.weight.shape == (HIDDEN, 64) and torch.equal(dit.img_in.weight, base)


# endregion

# region engine, sampler and processing hooks


def _engine(patcher, vae_scale=(0.1159, 0.3611)):
    from backend.diffusion_engine.flux import Flux

    engine = object.__new__(Flux)
    shift, scale = vae_scale
    first_stage = SimpleNamespace(process_in=lambda z: (z - shift) * scale)
    engine.forge_objects = SimpleNamespace(unet=patcher, vae=SimpleNamespace(first_stage_model=first_stage))
    engine.is_inpaint = patcher.model.diffusion_model.in_channels // 4 > 32
    engine._encode_first_stage = lambda x: first_stage.process_in(x[:, :1].repeat(1, 16, 1, 1)[:, :, ::8, ::8])
    return engine


def test_engine_fits_the_concat_condition_per_model():
    from backend.nn import flux_tools

    x = torch.zeros(2, 16, 4, 4)
    sd_like = torch.zeros(2, 5, 1, 1)  # img2img_image_conditioning's dummy for non-inpaint models

    dev = _engine(_patcher(_tiny_dit(16)))
    assert dev.fit_concat_condition(x, sd_like) == (sd_like, False)  # FLUX.1 [dev]: unchanged

    depth = _engine(_patcher(_tiny_dit(32)))
    control = torch.randn(2, 16, 4, 4)
    cond, takes = depth.fit_concat_condition(x, control)
    assert takes and torch.equal(cond, control)
    cond, takes = depth.fit_concat_condition(x, sd_like)  # no control unit: Comfy's zero latent
    assert takes and cond.shape == (2, 16, 4, 4) and torch.allclose(cond, torch.full_like(cond, -0.1159 * 0.3611))

    fill = _engine(_patcher(_tiny_dit(96)))
    image_cond = fill.fill_concat_conditioning(torch.zeros(2, 3, 32, 32), torch.ones(2, 1, 32, 32), x)
    cond, takes = fill.fit_concat_condition(x, image_cond)
    assert takes and cond.shape == (2, flux_tools.FILL_CHANNELS, 4, 4) and torch.all(cond[:, 16:] == 1)

    svdq = _engine(_patcher(_tiny_dit(16)))  # Nunchaku SVDQuant FLUX.1 runs on this engine without a plain img_in
    svdq.forge_objects.unet = SimpleNamespace(model=SimpleNamespace(diffusion_model=torch.nn.Module()), patches={}, backup={})
    assert svdq.flux_extra_channels() == 0 and svdq.fit_concat_condition(x, sd_like) == (sd_like, False)


def test_sampling_function_hands_the_fitted_condition_to_c_concat():
    import inspect

    from backend.sampling import sampling_function

    src = inspect.getsource(sampling_function.sampling_function)
    assert "fit_concat_condition" in src and "takes_concat" in src
    assert src.index("fit_concat_condition") < src.index('["c_concat"] = Condition(image_cond_in)')


def test_processing_builds_fill_conditioning_in_txt2img_and_img2img(monkeypatch):
    from remi.testing import webui_state

    with webui_state():
        from modules import processing

        _check_fill_hooks(processing, monkeypatch)


def _check_fill_hooks(processing, monkeypatch):
    calls = []
    sd_model = SimpleNamespace(is_inpaint=True, fill_concat_conditioning=lambda source, mask, latent: (calls.append((source, mask, latent)), torch.ones(latent.shape[0], 80, *latent.shape[-2:]))[1])
    monkeypatch.setattr(processing.shared, "sd_model", sd_model)
    x = torch.zeros(2, 16, 4, 6)
    out = processing.txt2img_image_conditioning(sd_model, x, 48, 32)
    assert out.shape == (2, 80, 4, 6) and calls[-1][1] is None and calls[-1][0].shape == (2, 3, 32, 48) and torch.all(calls[-1][0] == 0)

    p = object.__new__(processing.StableDiffusionProcessingImg2Img)
    p.sd_model = sd_model
    p.inpainting_mask_weight = 1.0
    source = torch.rand(1, 3, 32, 48) * 2 - 1
    mask = torch.zeros(1, 1, 32, 48)
    mask[..., 8:24, 16:32] = 1
    out = p.img2img_image_conditioning(source, torch.zeros(1, 16, 4, 6), image_mask=mask)
    assert out.shape == (1, 80, 4, 6)
    sent_source, sent_mask, _ = calls[-1]
    assert torch.equal(sent_mask, mask) and torch.allclose(sent_source, source * (1 - mask))


def test_processing_keeps_the_sd_layout_for_sd_inpaint_models(monkeypatch):
    from remi.testing import webui_state

    with webui_state():
        from modules import processing

        _check_sd_layout(processing, monkeypatch)


def _check_sd_layout(processing, monkeypatch):
    p = object.__new__(processing.StableDiffusionProcessingImg2Img)
    sd_model = SimpleNamespace(is_inpaint=True, get_first_stage_encoding=lambda z: z, encode_first_stage=lambda img: img[:, :1].repeat(1, 4, 1, 1)[:, :, ::8, ::8])
    monkeypatch.setattr(processing.shared, "sd_model", sd_model)
    p.inpainting_mask_weight = 1.0
    out = p.img2img_image_conditioning(torch.zeros(1, 3, 32, 32), torch.zeros(1, 4, 4, 4), image_mask=torch.ones(1, 1, 32, 32))
    assert out.shape == (1, 5, 4, 4)


# endregion

# region advice


def _advice_p(channels, *, cfg, name="flux1-fill-dev.safetensors", strength=None, loras=()):
    sd_model = SimpleNamespace(flux_extra_channels=lambda: channels, sd_checkpoint_info=SimpleNamespace(filename=f"/m/{name}"))
    extra = {"lora": [SimpleNamespace(items=[lora, "0.85"]) for lora in loras]}
    return SimpleNamespace(sd_model=sd_model, distilled_cfg_scale=cfg, init_images=[object()] if strength is not None else None, denoising_strength=strength, extra_network_data=extra)


def test_advice_names_the_official_recipe():
    from backend.nn.flux_tools import flux_tools_workflow_advice

    msgs = [str(m) for m in flux_tools_workflow_advice(_advice_p(80, cfg=3.5, strength=0.6))]
    assert any("FLUX.1 Fill" in m and "30" in m for m in msgs) and any("Denoising strength 0.6" in m for m in msgs)
    assert flux_tools_workflow_advice(_advice_p(80, cfg=30.0, strength=1.0)) == []
    msgs = [str(m) for m in flux_tools_workflow_advice(_advice_p(16, cfg=30.0, name="flux1-depth-dev.safetensors"))]
    assert len(msgs) == 1 and "FLUX.1 Depth" in msgs[0] and "10" in msgs[0]
    msgs = [str(m) for m in flux_tools_workflow_advice(_advice_p(16, cfg=3.5, name="flux1-dev-fp8.safetensors", loras=["flux1-canny-dev-lora"]))]
    assert len(msgs) == 1 and "FLUX.1 Canny" in msgs[0]
    assert flux_tools_workflow_advice(_advice_p(0, cfg=3.5, name="flux1-dev.safetensors")) == []
    assert flux_tools_workflow_advice(SimpleNamespace(sd_model=SimpleNamespace())) == []


def test_advice_is_registered_without_claiming_a_model_or_preset():
    from backend.nn import dit_capabilities_ext, dit_registry

    dit_capabilities_ext.register_extended_dit_capabilities()
    cap = dit_registry.get_dit_capability("flux1_tools")
    assert cap is not None and cap.workflow_advice is not None and cap.preset_arch is None
    assert dit_registry.capability_for_preset("flux") is None and dit_registry.capability_for_dit_cls("Flux") is None
    assert dit_registry.capability_for_state_dict({"img_in.weight": torch.zeros(1)}) is not cap
    # the Skip Layer Guidance script's comment hook collects every capability's advice
    assert any("FLUX.1 Fill" in str(m) for m in dit_registry.collect_workflow_advice(_advice_p(80, cfg=3.5)))


# endregion
