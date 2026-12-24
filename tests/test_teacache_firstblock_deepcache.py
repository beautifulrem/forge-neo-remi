"""Tests for PR 2: TeaCache, FirstBlock Cache, DeepCache (SDXL/UNet), and
CPU-pinned Spectrum history offload across Anima, FLUX, Qwen-Image, MOSS-Image,
Z-Image (NextDiT), and SDXL."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SPECTRUM_ROOT = str(REPO / "extensions-builtin" / "sd_forge_spectrum")
if SPECTRUM_ROOT not in sys.path:
    sys.path.insert(0, SPECTRUM_ROOT)

from lib_spectrum import forecaster  # noqa: E402
from lib_spectrum.deepcache import DeepCacheController, default_branch_depth, is_deepcache_unet  # noqa: E402
from lib_spectrum.forecaster import ChebyshevForecaster, SpectrumNode, predict_branches  # noqa: E402
from lib_spectrum.modes import (  # noqa: E402
    FORECAST_MODES,
    MagCacheForecaster,
    MagCacheTracker,
    TaylorSeerForecaster,
    restore_history_tensor,
    should_offload_history,
    store_history_tensor,
)
from lib_spectrum.teacache import resolve_dit_probe  # noqa: E402

from backend import operations  # noqa: E402
from backend.args import dynamic_args  # noqa: E402
from backend.nn.anima import Anima  # noqa: E402
from backend.nn.flux import IntegratedFluxTransformer2DModel  # noqa: E402
from backend.nn.lumina import NextDiT  # noqa: E402
from backend.nn.moss_image import MOSSImage  # noqa: E402
from backend.nn.qwen import QwenImageTransformer2DModel  # noqa: E402
from backend.nn.qwen21 import QwenImage21Transformer2DModel  # noqa: E402
from backend.nn.unet import IntegratedUNet2DConditionModel  # noqa: E402


class _FakePatcher:
    def __init__(self, dit):
        predictor = SimpleNamespace(timestep=lambda s: s, calculate_denoised=lambda _s, out, _x: out)
        self.model = SimpleNamespace(diffusion_model=dit, predictor=predictor)
        self.model_options = {}

    def clone(self):
        c = _FakePatcher(self.model.diffusion_model)
        c.model = self.model
        c.model_options = dict(self.model_options)
        return c

    def set_model_unet_function_wrapper(self, fn):
        self.model_options["model_function_wrapper"] = fn


def _patch_spectrum(dit, tmp_path, *, mode: str, steps: int = 8, warmup: int = 2, tail: int = 1, window: int = 3, verbose: bool = False):
    return SpectrumNode.patch(
        _FakePatcher(dit),
        steps=steps,
        weight=0.25,
        degree=2,
        lam=0.1,
        window_size=window,
        flex_window=0.0,
        warmup_steps=warmup,
        stop_caching_step=0.95,
        tail_actual_steps=tail,
        history_size=6,
        schedule="Window",
        refresh_ratio=0.0,
        sea_beta=2.0,
        compat_policy="Conservative",
        verbose=verbose,
        sea_cache_dir=str(tmp_path),
        sea_cache_context={},
        forecast_mode=mode,
    )


def _init_small(module: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    with torch.no_grad():
        for mod in module.modules():
            cls_name = type(mod).__name__
            for pname, p in mod.named_parameters(recurse=False):
                if p.ndim >= 2:
                    p.normal_(0.0, 0.02)
                elif pname == "bias" or cls_name == "ZeroCenteredRMSNorm":
                    p.zero_()
                elif isinstance(mod, (torch.nn.LayerNorm, torch.nn.RMSNorm)):
                    p.fill_(1.0)
                else:
                    p.normal_(0.0, 0.02)
    return module.eval()


def _make_flux():
    return _init_small(
        IntegratedFluxTransformer2DModel(
            in_channels=4,
            out_channels=4,
            vec_in_dim=16,
            context_in_dim=16,
            hidden_size=32,
            mlp_ratio=2.0,
            num_heads=2,
            depth=2,
            depth_single_blocks=2,
            axes_dim=[4, 6, 6],
            theta=10000,
            patch_size=2,
            qkv_bias=True,
            guidance_embed=True,
        ),
        seed=1,
    )


def _make_qwen():
    return _init_small(
        QwenImageTransformer2DModel(
            patch_size=2,
            in_channels=16,
            out_channels=4,
            num_layers=3,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=16,
            pooled_projection_dim=16,
            axes_dims_rope=(4, 6, 6),
        ),
        seed=2,
    )


def _make_qwen21():
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        return _init_small(
            QwenImage21Transformer2DModel(
                in_channels=8,
                out_channels=8,
                num_layers=3,
                attention_head_dim=16,
                num_attention_heads=2,
                context_in_dim=16,
                axes_dims_rope=(4, 6, 6),
            ),
            seed=3,
        )


def _make_moss():
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        return _init_small(MOSSImage(dim=32, ffn_dim=64, num_heads=2, num_layers=3, text_dim=16, latent_channels=8), seed=4)


def _make_zimage():
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        return _init_small(
            NextDiT(
                patch_size=2,
                in_channels=4,
                dim=32,
                n_layers=3,
                n_refiner_layers=1,
                n_heads=2,
                multiple_of=8,
                ffn_dim_multiplier=2.0,
                qk_norm=True,
                cap_feat_dim=16,
                axes_dims=(4, 6, 6),
                z_image_modulation=True,
            ),
            seed=5,
        )


def _make_anima():
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        return _init_small(
            Anima(
                in_channels=4,
                out_channels=4,
                patch_spatial=2,
                patch_temporal=1,
                model_channels=32,
                num_blocks=3,
                num_heads=2,
                crossattn_emb_channels=16,
                adaln_lora_dim=16,
                concat_padding_mask=True,
            ),
            seed=6,
        )


def _make_sdxl_unet():
    return _init_small(
        IntegratedUNet2DConditionModel(
            in_channels=4,
            model_channels=32,
            out_channels=4,
            num_res_blocks=1,
            channel_mult=(1, 2, 2),
            use_spatial_transformer=True,
            transformer_depth=[0, 1, 1],
            transformer_depth_middle=1,
            transformer_depth_output=[0, 0, 1, 1, 1, 1],
            context_dim=16,
            num_head_channels=16,
            use_linear_in_transformer=True,
            num_classes="sequential",
            adm_in_channels=16,
        ),
        seed=7,
    )


# region 1. CPU-pinned history offload helpers


def test_cpu_history_offload_policies_and_forecaster_device_tracking(monkeypatch):
    cpu_t = torch.randn(2, 4, 8)
    assert should_offload_history(cpu_t, slots=10) is False

    fake_cuda_small = SimpleNamespace(device=torch.device("cuda", 0), numel=lambda: 1024, element_size=lambda: 2)
    fake_cuda_big = SimpleNamespace(device=torch.device("cuda", 0), numel=lambda: 8 * 1024 * 1024, element_size=lambda: 2)

    monkeypatch.delenv("REMI_SPECTRUM_CPU_HISTORY", raising=False)
    assert should_offload_history(fake_cuda_small, slots=2) is False
    assert should_offload_history(fake_cuda_big, slots=6) is True

    monkeypatch.setenv("REMI_SPECTRUM_CPU_HISTORY", "1")
    assert should_offload_history(fake_cuda_small, slots=1) is True

    monkeypatch.setenv("REMI_SPECTRUM_CPU_HISTORY", "0")
    assert should_offload_history(fake_cuda_big, slots=10) is False

    # Roundtrip store/restore on CPU preserves exact values
    stored = store_history_tensor(cpu_t, offload_cpu=False)
    assert stored is not cpu_t
    torch.testing.assert_close(restore_history_tensor(stored, cpu_t.device), cpu_t)

    # All forecasters track device/dtype and predict cleanly
    for fc in (
        ChebyshevForecaster(degree=1, history_size=4, lam=0.1, steps=8, weight=0.5),
        TaylorSeerForecaster(order=1, history_size=4),
        MagCacheForecaster(decay=0.9),
    ):
        for s in range(3):
            fc.update(s, cpu_t + 0.05 * s)
        assert fc.device == cpu_t.device and fc.dtype == cpu_t.dtype
        pred = predict_branches([fc], 3)
        assert pred.shape == cpu_t.shape and pred.device == cpu_t.device and torch.isfinite(pred).all()

    tracker = MagCacheTracker()
    assert tracker.observe_actual(cpu_t + 0.01, cpu_t) is not None


# endregion


# region 2. TeaCache & FirstBlock across all 6 DiT architectures


@pytest.mark.parametrize("mode", ("TeaCache", "FirstBlock"))
@pytest.mark.parametrize("arch", ("anima", "flux", "qwen", "qwen21", "moss", "zimage"))
def test_teacache_and_firstblock_skip_blocks_across_all_six_dits(monkeypatch, tmp_path, mode, arch):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    monkeypatch.setattr(dynamic_args, "image_slots", [], raising=False)
    monkeypatch.setattr(dynamic_args, "zimage", False, raising=False)

    if arch == "anima":
        dit = _make_anima()
        x = torch.randn(2, 4, 1, 8, 8)
        ctx = torch.randn(2, 5, 16)
        extra_c = {}
        second_block = dit.blocks[1]
    elif arch == "flux":
        dit = _make_flux()
        x = torch.randn(2, 4, 8, 8)
        ctx = torch.randn(2, 5, 16)
        extra_c = {"y": torch.randn(2, 16), "guidance": torch.tensor([3.5, 3.5])}
        second_block = dit.double_blocks[1]
    elif arch == "qwen":
        dit = _make_qwen()
        x = torch.randn(2, 4, 1, 8, 8)
        ctx = torch.randn(2, 5, 16)
        extra_c = {}
        second_block = dit.transformer_blocks[1]
    elif arch == "qwen21":
        dit = _make_qwen21()
        x = torch.randn(2, 8, 4, 4)
        ctx = torch.randn(2, 5, 16)
        extra_c = {}
        second_block = dit.transformer_blocks[1]
    elif arch == "moss":
        dit = _make_moss()
        x = torch.randn(2, 8, 4, 4)
        ctx = torch.randn(2, 5, 16)
        extra_c = {}
        second_block = dit.layers[1]
    else:
        dit = _make_zimage()
        x = torch.randn(2, 4, 8, 8)
        ctx = torch.randn(2, 5, 16)
        extra_c = {}
        second_block = dit.layers[1]

    probe = resolve_dit_probe(dit)
    assert probe is not None and probe.arch == arch

    patched = _patch_spectrum(dit, tmp_path / f"{arch}_{mode}", mode=mode, steps=8, warmup=2, tail=1, window=4, verbose=True)
    wrapper = patched.model_options["model_function_wrapper"]
    logged = []
    monkeypatch.setattr(forecaster.logger, "info", lambda message, *args: logged.append(message % args))

    def model_fn(inp, t, **c):
        c_call = dict(c)
        context = c_call.pop("c_crossattn")
        return dit(inp, t, context, **c_call)

    block0_calls = 0
    block1_calls = 0

    def count_b0(_m, _args, kwargs, *_rest):
        nonlocal block0_calls
        if kwargs.get("kv_out") is not None:
            return
        block0_calls += 1

    def count_b1(_m, _args, kwargs, _out):
        nonlocal block1_calls
        if kwargs.get("kv_out") is not None:
            return
        block1_calls += 1

    h0 = probe.first_block.register_forward_pre_hook(count_b0, with_kwargs=True) if mode == "FirstBlock" else probe.first_block.register_forward_hook(count_b0, with_kwargs=True)
    h1 = second_block.register_forward_hook(count_b1, with_kwargs=True)
    try:
        with torch.inference_mode():
            for step in range(8):
                # Smoothly evolving latent & timestep (typical mid-denoising trajectory)
                sigma = torch.tensor([0.90 - step * 0.015, 0.90 - step * 0.015])
                xt = x + 0.002 * step
                out = wrapper(
                    model_fn,
                    {
                        "input": xt,
                        "timestep": sigma,
                        "c": {"c_crossattn": ctx, "transformer_options": {}, **extra_c},
                        "cond_or_uncond": [0, 1],
                    },
                )
                assert out.shape == x.shape and torch.isfinite(out).all()
    finally:
        h0.remove()
        h1.remove()

    # Both modes MUST skip Blocks 1..N-1 on cache hits while respecting warmup + tail
    assert block1_calls < 8, f"{mode} on {arch} did not skip deep blocks (block1_calls={block1_calls})"
    if mode == "TeaCache":
        # TeaCache exits in Block-0's pre-hook: Block 0 itself does not finish on hits!
        assert block0_calls == block1_calls < 8
    else:
        # FirstBlock executes Block 0 on every step, skipping Blocks 1..N-1 on hits!
        assert block0_calls == 8 and block1_calls < 8
    assert [sum(line.endswith(mode) for line in logged) for mode in ("mode=actual", "mode=cached")] == [block1_calls, 8 - block1_calls]


def test_teacache_split_cfg_branches_remain_isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    dit = _make_flux()
    patched = _patch_spectrum(dit, tmp_path / "split_cfg", mode="TeaCache", steps=6, warmup=2, tail=1, window=4)
    wrapper = patched.model_options["model_function_wrapper"]

    x = torch.randn(1, 4, 8, 8)
    ctx_c = torch.randn(1, 5, 16)
    ctx_u = torch.randn(1, 5, 16)
    y_c = torch.randn(1, 16)
    y_u = torch.randn(1, 16)
    g = torch.tensor([3.5])

    def model_fn(inp, t, **c):
        c_call = dict(c)
        context = c_call.pop("c_crossattn")
        return dit(inp, t, context, **c_call)

    with torch.inference_mode():
        for step in range(6):
            sigma = torch.tensor([0.85 - step * 0.01])
            xt = x + 0.001 * step
            out_u = wrapper(model_fn, {"input": xt, "timestep": sigma, "c": {"c_crossattn": ctx_u, "y": y_u, "guidance": g, "transformer_options": {}}, "cond_or_uncond": [1]})
            out_c = wrapper(model_fn, {"input": xt, "timestep": sigma, "c": {"c_crossattn": ctx_c, "y": y_c, "guidance": g, "transformer_options": {}}, "cond_or_uncond": [0]})
            assert out_u.shape == x.shape and out_c.shape == x.shape
            assert not torch.allclose(out_u, out_c)


# endregion


# region 3. DeepCache on SDXL / IntegratedUNet2DConditionModel


def test_deepcache_sdxl_unet_skips_middle_and_deep_blocks(tmp_path):
    unet = _make_sdxl_unet()
    assert is_deepcache_unet(unet) is True
    assert default_branch_depth(unet) >= 1
    assert set(FORECAST_MODES) == {"Chebyshev", "TaylorSeer", "MagCache", "TeaCache", "FirstBlock", "DeepCache"}

    patched = _patch_spectrum(unet, tmp_path / "sdxl_dc", mode="DeepCache", steps=8, warmup=2, tail=1, window=3)
    wrapper = patched.model_options["model_function_wrapper"]

    x = torch.randn(2, 4, 16, 16)
    ctx = torch.randn(2, 5, 16)
    y = torch.randn(2, 16)

    def model_fn(inp, t, **c):
        return unet(inp, t, context=c["c_crossattn"], y=c["y"], control=c.get("control"), transformer_options=c["transformer_options"])

    mid_calls = 0
    out_head_calls = 0

    def count_mid(*_a, **_kw):
        nonlocal mid_calls
        mid_calls += 1

    def count_out(*_a, **_kw):
        nonlocal out_head_calls
        out_head_calls += 1

    hm = unet.middle_block.register_forward_hook(count_mid)
    ho = unet.out.register_forward_hook(count_out)
    try:
        with torch.inference_mode():
            for step in range(8):
                sigma = torch.tensor([800.0 - step * 80.0, 800.0 - step * 80.0])
                xt = x + 0.01 * step
                out = wrapper(
                    model_fn,
                    {"input": xt, "timestep": sigma, "c": {"c_crossattn": ctx, "y": y, "transformer_options": {}}, "cond_or_uncond": [0, 1]},
                )
                assert out.shape == x.shape and torch.isfinite(out).all()
    finally:
        hm.remove()
        ho.remove()

    # Shallow head runs every step (8), while deep middle_block is skipped on DeepCache reuse steps
    assert out_head_calls == 8
    assert mid_calls < 8

    # Verify ControlNet, attn patches, and block_inner_modifiers safely bypass DeepCache reuse
    dc = DeepCacheController(depth=default_branch_depth(unet))
    with torch.inference_mode():
        for extra_call in (
            {"control": {"input": [], "middle": [], "output": []}, "opts": {}},
            {"control": None, "opts": {"patches": {"attn2_patch": [lambda q, k, v, _e: (q, k, v)]}}},
            {"control": None, "opts": {"block_inner_modifiers": [lambda h, *_a: h]}},
        ):
            payload = {"mode": "reuse", "depth": dc.depth, "trunk": torch.zeros(1), "used": False}
            out_bypass = unet(x, torch.tensor([500.0, 500.0]), context=ctx, y=y, control=extra_call["control"], transformer_options={**extra_call["opts"], "_remi_deepcache": payload})
            assert out_bypass.shape == x.shape and payload["used"] is False


def test_teacache_rejects_large_latent_jump_and_invalidates_on_control(monkeypatch, tmp_path):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    dit = _make_flux()
    patched = _patch_spectrum(dit, tmp_path / "tc_guard", mode="TeaCache", steps=6, warmup=1, tail=0, window=4)
    wrapper = patched.model_options["model_function_wrapper"]
    ctrl = wrapper.__closure__[next(i for i, c in enumerate(wrapper.__closure__) if hasattr(c.cell_contents, "specialized_cache"))].cell_contents.specialized_cache

    def model_fn(inp, t, **c):
        c_call = dict(c)
        return dit(inp, t, c_call.pop("c_crossattn"), **c_call)

    x = torch.randn(1, 4, 8, 8)
    ctx = torch.randn(1, 5, 16)
    y = torch.randn(1, 16)
    g = torch.tensor([3.5])
    with torch.inference_mode():
        # Step 0 warmup
        wrapper(model_fn, {"input": x, "timestep": torch.tensor([0.90]), "c": {"c_crossattn": ctx, "y": y, "guidance": g, "transformer_options": {}}, "cond_or_uncond": [0]})
        assert 0 in ctrl.branches and ctrl.hits == 0
        # Step 1 with huge latent jump at nearly identical sigma must NOT reuse cached residual
        wrapper(model_fn, {"input": x + 10.0, "timestep": torch.tensor([0.899]), "c": {"c_crossattn": ctx, "y": y, "guidance": g, "transformer_options": {}}, "cond_or_uncond": [0]})
        assert ctrl.hits == 0
        # Step 2 with ControlNet active invalidates branch cache and skips recording
        wrapper(model_fn, {"input": x + 10.0, "timestep": torch.tensor([0.898]), "c": {"c_crossattn": ctx, "y": y, "guidance": g, "control": {"input": [], "output": []}, "transformer_options": {}}, "cond_or_uncond": [0]})
        assert 0 not in ctrl.branches


def test_deepcache_falls_back_gracefully_on_non_unet_models(monkeypatch, tmp_path):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    dit = _make_flux()
    patched = _patch_spectrum(dit, tmp_path / "dc_on_flux", mode="DeepCache", steps=6, warmup=2, tail=1, window=3)
    wrapper = patched.model_options["model_function_wrapper"]

    def model_fn(inp, t, **c):
        c_call = dict(c)
        return dit(inp, t, c_call.pop("c_crossattn"), **c_call)

    x = torch.randn(1, 4, 8, 8)
    ctx = torch.randn(1, 5, 16)
    with torch.inference_mode():
        for step in range(6):
            out = wrapper(
                model_fn,
                {"input": x, "timestep": torch.tensor([0.9 - step * 0.01]), "c": {"c_crossattn": ctx, "y": torch.randn(1, 16), "guidance": torch.tensor([3.5]), "transformer_options": {}}, "cond_or_uncond": [0]},
            )
            assert out.shape == x.shape and torch.isfinite(out).all()


def test_teacache_and_deepcache_fallback_on_plain_identity_model(tmp_path):
    ident = torch.nn.Identity()
    with patch("lib_spectrum.forecaster.logger.info") as log_spy:
        _patch_spectrum(ident, tmp_path / "tc_id", mode="TeaCache")
        _patch_spectrum(ident, tmp_path / "dc_id", mode="DeepCache")
        assert log_spy.call_count >= 2

    # Unverified custom DiT classes with a ``blocks`` list must NOT get a broken generic probe
    class _UnverifiedDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

    assert resolve_dit_probe(_UnverifiedDiT()) is None

    # MOSS-Image in-place Block updates must NOT alias TeaCache/FirstBlock residuals to zero
    moss = _make_moss()
    patched = _patch_spectrum(moss, tmp_path / "moss_inplace", mode="FirstBlock", steps=4, warmup=2, tail=0, window=3)
    wrapper = patched.model_options["model_function_wrapper"]
    x = torch.randn(1, 8, 4, 4)
    ctx = torch.randn(1, 4, 16)
    with torch.inference_mode():
        wrapper(lambda inp, t, **c: moss(inp, t, c["c_crossattn"]), {"input": x, "timestep": torch.tensor([0.8]), "c": {"c_crossattn": ctx, "transformer_options": {}}, "cond_or_uncond": [0]})
    # Verify actual_probe and non-zero deep residual were recorded independently of in-place block writes
    # (captured via SpectrumState's specialized_cache inside wrapper closure)
    ctrl = wrapper.__closure__[next(i for i, c in enumerate(wrapper.__closure__) if hasattr(c.cell_contents, "specialized_cache"))].cell_contents.specialized_cache
    entry = ctrl.branches[0]
    assert entry.residual is not None and entry.residual.abs().max() > 0
    assert entry.actual_probe is not None and entry.actual_probe.abs().max() > 0
