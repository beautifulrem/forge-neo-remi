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


def _svdq_patcher(loras, *, original=64, current=64):
    """A unet patcher around ``backend.nn.svdq.SVDQFluxTransformer2DModel``'s shape: the Nunchaku
    transformer under ``.model`` (its x_embedder possibly still widened by an earlier LoRA), ``.loras``."""
    nunchaku = SimpleNamespace(_original_in_channels=original, config=SimpleNamespace(in_channels=current), x_embedder=SimpleNamespace(in_features=current))
    dm = torch.nn.Module()
    dm.model, dm.loras = nunchaku, loras
    return SimpleNamespace(model=SimpleNamespace(diffusion_model=dm), patches={}, backup={})


def test_svdq_flux1_takes_the_channels_of_its_queued_control_lora(tmp_path):
    from safetensors.torch import save_file

    from backend.nn import flux_tools

    canny = tmp_path / "flux1-canny-dev-lora.safetensors"
    save_file({"img_in.lora_A.weight": torch.zeros(4, 128), "img_in.lora_B.weight": torch.zeros(3072, 4)}, str(canny))
    turbo = tmp_path / "turbo.safetensors"
    save_file({"transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(4, 3072)}, str(turbo))
    diffusers = tmp_path / "diffusers-canny.safetensors"
    save_file({"transformer.x_embedder.lora_A.weight": torch.zeros(4, 128)}, str(diffusers))

    assert flux_tools.lora_file_img_in_width(canny) == 128 and flux_tools.lora_file_img_in_width(turbo) == 0
    assert flux_tools.lora_file_img_in_width(diffusers) == 128 and flux_tools.lora_file_img_in_width(tmp_path / "missing.safetensors") == 0
    assert flux_tools.extra_channels(_svdq_patcher([])) == 0
    assert flux_tools.extra_channels(_svdq_patcher([(str(canny), 0.85)])) == 16
    assert flux_tools.extra_channels(_svdq_patcher([(str(turbo), 1.0)], current=128)) == 0  # an earlier LoRA's widened x_embedder
    assert flux_tools.extra_channels(_svdq_patcher([], original=384, current=384)) == 80  # an SVDQ FLUX.1 Fill


class _FakeNunchakuFlux:
    """The x_embedder part of Nunchaku's NunchakuFluxTransformer2dModel LoRA handling, as its source has it:
    ``_update_unquantized_part_lora_params`` widens a module with ``_expand_module`` (which copies the
    module's *current* weight into the base copy ``_unquantized_part_sd``), then loads base + B @ A;
    ``reset_x_embedder`` copies the current weight's first columns into the base copy; ``reset_lora``
    loads the base first, then narrows."""

    def __init__(self, weight):
        self._original_in_channels = weight.shape[1]
        self._unquantized_part_sd = {"x_embedder.weight": weight.clone()}
        self._unquantized_part_loras = {}
        self.x_embedder = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        self.x_embedder.weight.data.copy_(weight)
        self.comfy_lora_meta_list, self.comfy_lora_sd_list = [], []

    def _linear(self, weight):
        module = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        module.weight.data.copy_(weight)
        self.x_embedder = module

    def _update_unquantized_part_lora_params(self):
        a, b = self._unquantized_part_loras.get("x_embedder.lora_A.weight"), self._unquantized_part_loras.get("x_embedder.lora_B.weight")
        base = self._unquantized_part_sd["x_embedder.weight"]
        if a is not None and a.shape[1] > base.shape[1]:  # _expand_module
            current = self.x_embedder.weight.data
            wide = torch.zeros(base.shape[0], a.shape[1])
            wide[:, : current.shape[1]] = current
            self._unquantized_part_sd["x_embedder.weight"] = wide.clone()
            self._linear(wide)
        base = self._unquantized_part_sd["x_embedder.weight"]
        if a is not None:
            a = torch.cat([a, torch.zeros(a.shape[0], base.shape[1] - a.shape[1])], dim=1)
        self._linear(base if a is None else base + b @ a)

    def update_lora_params(self, state_dict):
        unquantized = {k: v for k, v in state_dict.items() if "transformer_blocks" not in k}
        if self._unquantized_part_loras or unquantized:
            self._unquantized_part_loras = unquantized
            self._update_unquantized_part_lora_params()

    def reset_x_embedder(self):
        if self.x_embedder.in_features != self._original_in_channels:
            narrow = self.x_embedder.weight.data[:, : self._original_in_channels].clone()
            self._unquantized_part_sd["x_embedder.weight"] = narrow.clone()
            self._linear(narrow)

    def reset_lora(self):
        if self._unquantized_part_loras:
            self._unquantized_part_loras = {}
            self._update_unquantized_part_lora_params()
        self.reset_x_embedder()


def test_svdq_lora_changes_never_bake_a_lora_into_the_base(monkeypatch):
    """A Depth / Canny LoRA widens x_embedder 64 -> 128; the next LoRA set (none, a style LoRA, a LoRA with
    its own 64-input x_embedder) runs on the base weights, and no LoRA stays in a later image."""

    from backend.nn import svdq

    gen = torch.Generator().manual_seed(0)
    base = torch.randn(4, 64, generator=gen)
    files = {
        "canny": {"x_embedder.lora_A.weight": torch.randn(2, 128, generator=gen), "x_embedder.lora_B.weight": torch.randn(4, 2, generator=gen)},
        "style": {"transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(1)},
        "x64": {"x_embedder.lora_A.weight": torch.randn(2, 64, generator=gen), "x_embedder.lora_B.weight": torch.randn(4, 2, generator=gen)},
    }
    monkeypatch.setattr(svdq, "load_state_dict_in_safetensors", lambda path: files[path], raising=False)
    monkeypatch.setattr(svdq, "compose_lora", lambda loras: {k: v for sd, _ in loras for k, v in sd.items()}, raising=False)
    model = _FakeNunchakuFlux(base)
    wrapper = svdq.SVDQFluxTransformer2DModel.__new__(svdq.SVDQFluxTransformer2DModel)
    torch.nn.Module.__init__(wrapper)

    def run(*names):
        wrapper.loras = [(name, 1.0) for name in names]
        wrapper._sync_loras(model)
        return model.x_embedder.weight.data

    def merged(name, width):
        a, b = files[name]["x_embedder.lora_A.weight"], files[name]["x_embedder.lora_B.weight"]
        wide = torch.zeros(4, width)
        wide[:, :64] = base
        return wide + b @ torch.cat([a, torch.zeros(2, width - a.shape[1])], dim=1)

    assert torch.allclose(run("canny"), merged("canny", 128))
    assert torch.equal(run("style"), base)  # narrowed back to the base, not to base + the Canny LoRA
    assert torch.allclose(run("x64"), merged("x64", 64))
    assert torch.allclose(run("canny"), merged("canny", 128))  # widened from the base, not from base + x64
    assert torch.equal(run(), base) and torch.equal(model._unquantized_part_sd["x_embedder.weight"], base)
    calls = []
    model.reset_lora = lambda: calls.append("reset")
    run()  # the same (no) LoRAs again: nothing to do
    assert calls == []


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


def test_resize_and_fill_border_matches_images_resize_image():
    import numpy as np
    from PIL import Image

    from backend.nn.flux_tools import resize_and_fill_border

    with _webui():
        from modules import images

        # images.resize_image mode 2 on a photo whose every pixel differs: the filled border repeats the
        # photo's edge rows / columns, so along the fill direction it is constant; the photo is not
        rng = np.random.default_rng(0)
        for source, target, axis, band in (((512, 768), (768, 768), 1, (128, 640)), ((768, 512), (768, 768), 0, (128, 640)), ((640, 480), (1024, 512), 1, (171, 853))):
            photo = Image.fromarray(rng.integers(0, 256, (source[1], source[0], 3), dtype=np.uint8))
            filled = np.asarray(images.resize_image(2, photo, *target)).astype(int)
            border = np.asarray(resize_and_fill_border(source, target)) > 127
            lo, hi = band
            keep = np.zeros(target[::-1], bool)
            if axis == 1:
                keep[:, lo:hi] = True
                stretched = np.abs(np.diff(filled[:, : lo - 1], axis=1)).sum() + np.abs(np.diff(filled[:, hi + 1 :], axis=1)).sum()
                varied = np.abs(np.diff(filled[:, lo + 1 : hi - 1], axis=1)).min(axis=1).sum()
            else:
                keep[lo:hi, :] = True
                stretched = np.abs(np.diff(filled[: lo - 1], axis=0)).sum() + np.abs(np.diff(filled[hi + 1 :], axis=0)).sum()
                varied = np.abs(np.diff(filled[lo + 1 : hi - 1], axis=0)).min(axis=0).sum()
            assert np.array_equal(border, ~keep)
            assert stretched == 0 and varied >= 0  # the band the formula marks is exactly what Resize and Fill stretched
        assert resize_and_fill_border((512, 512), (768, 768)) is None  # the same aspect: nothing is filled


def _webui():
    from remi.testing import webui_state

    return webui_state()


def _fill_p(processing, monkeypatch, channels, *, mask=None, invert=False, resize_mode=2, size=(512, 768)):
    from PIL import Image

    monkeypatch.setattr(processing.shared, "sd_model", SimpleNamespace(flux_extra_channels=lambda: channels))  # p.sd_model reads it
    p = object.__new__(processing.StableDiffusionProcessingImg2Img)
    p.init_images, p.image_mask, p.inpainting_mask_invert = [Image.new("RGB", size, (10, 200, 10))], mask, invert
    p.resize_mode, p.width, p.height = resize_mode, 768, 768
    return p


def test_fill_outpaints_the_border_resize_and_fill_adds(monkeypatch):
    import numpy as np
    from PIL import Image, ImageDraw

    from backend.nn.flux_tools import fill_outpaint

    with _webui():
        from modules import processing

        for channels, mode in ((0, 2), (16, 2), (80, 0), (80, 1)):  # [dev], Depth / Canny, Fill on other modes
            p = _fill_p(processing, monkeypatch, channels, resize_mode=mode)
            assert not fill_outpaint(p) and p.image_mask is None and p.init_images[0].size == (512, 768)

        p = _fill_p(processing, monkeypatch, 80)  # no mask: the border is the mask
        assert fill_outpaint(p)
        mask = np.asarray(p.image_mask)
        assert p.init_images[0].size == (768, 768) and mask.shape == (768, 768)
        assert (mask[:, :128] == 255).all() and (mask[:, 640:] == 255).all() and (mask[:, 128:640] == 0).all()
        assert np.asarray(p.init_images[0])[384, 384].tolist() == [10, 200, 10]

        user = Image.new("L", (512, 768), 0)
        ImageDraw.Draw(user).rectangle((100, 100, 200, 200), fill=255)
        p = _fill_p(processing, monkeypatch, 80, mask=user)  # a mask too: both are filled
        assert fill_outpaint(p)
        mask = np.asarray(p.image_mask)
        assert (mask[:, :128] == 255).all() and mask[150, 128 + 150] == 255 and mask[600, 384] == 0

        p = _fill_p(processing, monkeypatch, 80, mask=user, invert=True)  # "Inpaint not masked": inverted later, border still filled
        assert fill_outpaint(p)
        after = 255 - np.asarray(p.image_mask)  # what processing's inversion makes of it
        assert (after[:, :128] == 255).all() and after[150, 128 + 150] == 0 and after[600, 384] == 255


def test_img2img_init_outpaints_before_the_mask_is_read():
    import inspect

    with _webui():
        from modules import processing

        source = inspect.getsource(processing.StableDiffusionProcessingImg2Img.init)
    assert source.index("fill_outpaint(self)") < source.index("image_mask = self.image_mask")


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

# region Diffusers folders


def _bfl_checkpoint(in_channels):
    """A FLUX.1 [dev]-shaped BFL state dict (hidden 3072: diffusers' converter splits by it) whose 2-D
    weights keep their real row counts but only 2 columns, so every row split and swap is exercised;
    img_in keeps its width (it tells Fill, Depth / Canny and [dev] apart)."""
    dit = _tiny_dit(in_channels, device="meta", hidden=3072)
    gen = torch.Generator().manual_seed(1)
    out = {}
    for name, value in dit.state_dict().items():
        shape = (value.shape[0], min(2, value.shape[1])) if value.ndim == 2 and name != "img_in.weight" else tuple(value.shape)
        out[name.replace("_norm.weight", "_norm.scale")] = torch.randn(shape, generator=gen)  # BFL names the QK norms "scale"
    return out


def _write_component(directory, tensors, name="diffusion_pytorch_model.safetensors"):
    import safetensors.torch

    directory.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file({k: v.contiguous() for k, v in tensors.items()}, str(directory / name))


@pytest.mark.parametrize(("pipeline", "in_channels"), [("FluxFillPipeline", 96), ("FluxControlPipeline", 32), ("FluxPipeline", 16)])
def test_flux1_pipeline_folders_load_as_their_single_files(tmp_path, pipeline, in_channels):
    import json

    from diffusers.loaders.single_file_utils import convert_flux_transformer_checkpoint_to_diffusers

    from backend.nn.dit_registry import diffusers_checkpoint_info, is_diffusers_checkpoint_dir, load_diffusers_checkpoint_dir

    native = _bfl_checkpoint(in_channels)
    root = tmp_path / f"FLUX.1-{in_channels}-dev"
    _write_component(root / "transformer", convert_flux_transformer_checkpoint_to_diffusers(dict(native)))
    (root / "transformer" / "config.json").write_text(json.dumps({"_class_name": "FluxTransformer2DModel", "in_channels": in_channels * 4}))
    (root / "model_index.json").write_text(json.dumps({"_class_name": pipeline, "transformer": ["diffusers", "FluxTransformer2DModel"], "text_encoder": ["transformers", "CLIPTextModel"], "text_encoder_2": ["transformers", "T5EncoderModel"], "vae": ["diffusers", "AutoencoderKL"]}))
    _write_component(root / "text_encoder", {"text_model.final_layer_norm.weight": torch.ones(4), "text_model.encoder.layers.0.layer_norm1.bias": torch.zeros(4)}, "model.safetensors")
    _write_component(root / "text_encoder_2", {"shared.weight": torch.ones(8, 4), "encoder.final_layer_norm.weight": torch.ones(4)}, "model.safetensors")
    _write_component(root / "vae", {"decoder.conv_in.weight": torch.ones(4, 16, 3, 3)})

    assert is_diffusers_checkpoint_dir(root) and diffusers_checkpoint_info(root)[0] == "flux-1/diffusers"
    sd, _ = load_diffusers_checkpoint_dir(root)
    transformer = {k[len("model.diffusion_model.") :]: v for k, v in sd.items() if k.startswith("model.diffusion_model.")}
    assert set(transformer) == set(native)  # the exact inverse of diffusers' converter
    for key, value in native.items():
        assert torch.equal(transformer[key], value), key
    assert "text_encoders.clip_l.transformer.text_model.final_layer_norm.weight" in sd
    assert "text_encoders.t5xxl.transformer.encoder.final_layer_norm.weight" in sd and "vae.decoder.conv_in.weight" in sd

    from huggingface_guess import guess as guess_model
    from huggingface_guess import model_list

    from backend.loader import preprocess_state_dict

    guess = guess_model(preprocess_state_dict(dict(sd)))
    assert type(guess) is model_list.Flux and guess.unet_config["in_channels"] == in_channels  # img_in width / 4, as for the single file
    assert guess.inpaint_model() == (in_channels == 96)
    assert guess.clip_target(sd) == {"clip_l": "text_encoder", "t5xxl": "text_encoder_2"}

    # the transformer folder alone loads too
    assert is_diffusers_checkpoint_dir(root / "transformer")
    alone, _ = load_diffusers_checkpoint_dir(root / "transformer")
    assert set(alone) == {f"model.diffusion_model.{k}" for k in native}


def test_other_flux_family_folders_are_not_taken_for_flux1(tmp_path):
    import json

    from backend.nn.flux1_diffusers import is_flux1_checkpoint_dir

    for pipeline, transformer in (("Flux2Pipeline", "Flux2Transformer2DModel"), ("ChromaPipeline", "ChromaTransformer2DModel"), ("FluxPipeline", "ChromaTransformer2DModel")):
        root = tmp_path / pipeline / transformer
        _write_component(root / "transformer", {"x_embedder.weight": torch.zeros(1)})
        (root / "model_index.json").write_text(json.dumps({"_class_name": pipeline, "transformer": ["diffusers", transformer]}))
        assert not is_flux1_checkpoint_dir(root), (pipeline, transformer)


# endregion
