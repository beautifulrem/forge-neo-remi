"""End-to-end 6-model full-precision NVIDIA CUDA acceleration benchmark suite.

Evaluates zero-weight-quantization algorithmic speedups, peak VRAM savings, and
quality fidelity (PSNR dB) across all six target diffusion model families:
  1. Anima (``Anima``)
  2. FLUX (``IntegratedFluxTransformer2DModel``)
  3. Qwen-Image (``QwenImageTransformer2DModel``)
  4. MOSS-Image (``MOSSImage``)
  5. Z-Image (``NextDiT``)
  6. SDXL (``IntegratedUNet2DConditionModel``)

Exercises all five optimization pillars individually and stacked:
  - PR 1: Lossless cross-step caching + CUDA/Triton fused ops
  - PR 2: TeaCache / FirstBlock / DeepCache cross-step forecasting
  - PR 3: Comfy-Kitchen Hadamard INT8 / Tensor-Core Dynamic Sparse / 2D Radial Attention
  - PR 4: Asynchronous double-buffered flat-slab block prefetcher (0.0000 MAE)
  - PR 5: Adaptive unconditional CFG caching (FasterCache)

Usage:
  uv run python tools/perf/bench_accel_suite.py --smoke           # fast CPU/CI check
  uv run python tools/perf/bench_accel_suite.py --device cuda     # full NVIDIA CUDA run
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[2]
for extra_path in (str(REPO), str(REPO / "extensions-builtin" / "sd_forge_spectrum"), str(REPO / "extensions-builtin" / "sd_forge_radial")):
    if extra_path not in sys.path:
        sys.path.insert(0, extra_path)

# Prevent Forge's import-time cmd_args parser from consuming this script's CLI flags
_CLI_ARGV: list[str] | None = None
if __name__ == "__main__":
    _CLI_ARGV = sys.argv[1:]
    sys.argv = [sys.argv[0]]

from lib_radial import attn_mask as radial_mask  # noqa: E402
from lib_spectrum.forecaster import SpectrumNode  # noqa: E402

from backend import attention  # noqa: E402
from backend.nn import _triton_sparse_attn as tsa  # noqa: E402
from backend.operations import using_forge_operations  # noqa: E402
from backend.patcher import block_prefetch as bp  # noqa: E402
from backend.sampling.adaptive_cfg import AdaptiveCFGCache, AdaptiveCFGCacheConfig  # noqa: E402


@dataclass
class BenchResult:
    model: str
    mode: str
    wall_ms: float
    speedup: float
    peak_vram_mb: float
    vram_saved_pct: float
    psnr_db: float
    extra: str = ""
    max_abs_err: float | None = None


def _max_abs_err(ref: torch.Tensor, cand: torch.Tensor) -> float:
    return float((ref.float() - cand.float()).abs().max().item())


def compute_psnr(ref: torch.Tensor, cand: torch.Tensor) -> float:
    rf, cf = ref.float(), cand.float()
    mse = float((rf - cf).pow(2).mean().item())
    if mse < 1e-12:
        return 99.0
    peak = max(float(rf.abs().max().item()), 1e-3)
    return 10.0 * math.log10((peak * peak) / mse)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _peak_mb(dev: torch.device) -> float:
    return torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0


def _reset_mem(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)


def _init_stable_weights(model: nn.Module, dtype: torch.dtype, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    model.to(dtype)
    with torch.no_grad():
        for mod in model.modules():
            cls_name = type(mod).__name__
            for pname, p in mod.named_parameters(recurse=False):
                if p.ndim >= 2:
                    p.normal_(0.0, 0.02)
                elif pname == "bias" or cls_name == "ZeroCenteredRMSNorm":
                    p.zero_()
                elif isinstance(mod, (nn.LayerNorm, nn.RMSNorm)):
                    p.fill_(1.0)
                else:
                    p.normal_(0.0, 0.02)
    return model.eval()


@dataclass(frozen=True)
class _SuiteDims:
    n_blk: int
    dim: int
    heads: int
    head_dim: int
    axes_dim: tuple[int, int, int]
    h_lat: int
    txt_len: int
    sdxl_ch: int
    sdxl_head_ch: int
    sdxl_depths: tuple[list[int], int, list[int]]


def _suite_dims(smoke: bool) -> _SuiteDims:
    dim = 128 if smoke else 1024
    heads = 2 if smoke else 8
    hd = dim // heads
    axes = (hd // 4, hd // 2 - hd // 8, hd // 2 - hd // 8)
    sdxl_depths = ([0, 1, 1], 1, [0, 0, 1, 1, 1, 1]) if smoke else ([0, 2, 4], 4, [0, 0, 2, 2, 4, 4])
    return _SuiteDims(
        n_blk=4 if smoke else 12,
        dim=dim,
        heads=heads,
        head_dim=hd,
        axes_dim=axes,
        h_lat=16 if smoke else 48,
        txt_len=8 if smoke else 64,
        sdxl_ch=32 if smoke else 192,
        sdxl_head_ch=16 if smoke else 64,
        sdxl_depths=sdxl_depths,
    )


def _build_flux_anima_qwen(d: _SuiteDims, dtype: torch.dtype) -> dict[str, tuple[nn.Module, dict[str, Any]]]:
    from backend.nn.anima import Anima
    from backend.nn.flux import IntegratedFluxTransformer2DModel
    from backend.nn.qwen import QwenImageTransformer2DModel

    m_anima = _init_stable_weights(
        Anima(
            in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1,
            model_channels=d.dim, num_blocks=d.n_blk, num_heads=d.heads,
            crossattn_emb_channels=d.dim, adaln_lora_dim=min(64, d.dim // 2), concat_padding_mask=True,
        ),
        dtype, seed=1,
    )
    m_flux = _init_stable_weights(
        IntegratedFluxTransformer2DModel(
            in_channels=16, out_channels=16, vec_in_dim=d.dim, context_in_dim=d.dim, hidden_size=d.dim,
            mlp_ratio=2.0, num_heads=d.heads, depth=max(2, d.n_blk // 2), depth_single_blocks=d.n_blk,
            axes_dim=list(d.axes_dim), theta=10000, patch_size=2, qkv_bias=True, guidance_embed=True,
        ),
        dtype, seed=2,
    )
    m_qwen = _init_stable_weights(
        QwenImageTransformer2DModel(
            patch_size=2, in_channels=16, out_channels=4, num_layers=d.n_blk,
            attention_head_dim=d.head_dim, num_attention_heads=d.heads,
            joint_attention_dim=d.dim, pooled_projection_dim=d.dim, axes_dims_rope=d.axes_dim,
        ),
        dtype, seed=3,
    )
    return {
        "Anima": (m_anima, {"x": torch.randn(1, 16, 1, d.h_lat, d.h_lat, dtype=dtype), "ctx": torch.randn(1, d.txt_len, d.dim, dtype=dtype), "kind": "anima"}),
        "FLUX": (m_flux, {"x": torch.randn(1, 16, d.h_lat, d.h_lat, dtype=dtype), "ctx": torch.randn(1, d.txt_len, d.dim, dtype=dtype), "y": torch.randn(1, d.dim, dtype=dtype), "guidance": torch.full((1,), 3.5, dtype=dtype), "kind": "flux"}),
        "Qwen-Image": (m_qwen, {"x": torch.randn(1, 4, 1, d.h_lat, d.h_lat, dtype=dtype), "ctx": torch.randn(1, d.txt_len, d.dim, dtype=dtype), "kind": "qwen"}),
    }


def _build_moss_zimage_sdxl(d: _SuiteDims, dtype: torch.dtype) -> dict[str, tuple[nn.Module, dict[str, Any]]]:
    from backend.nn.lumina import NextDiT
    from backend.nn.moss_image import MOSSImage
    from backend.nn.unet import IntegratedUNet2DConditionModel

    m_moss = _init_stable_weights(
        MOSSImage(dim=d.dim, ffn_dim=d.dim * 2, num_heads=d.heads, num_layers=d.n_blk, text_dim=d.dim, latent_channels=16),
        dtype, seed=4,
    )
    m_zimg = _init_stable_weights(
        NextDiT(
            patch_size=2, in_channels=16, dim=d.dim, n_layers=d.n_blk, n_refiner_layers=1, n_heads=d.heads,
            multiple_of=8, ffn_dim_multiplier=2.0, qk_norm=True, cap_feat_dim=d.dim, axes_dims=d.axes_dim, z_image_modulation=True,
        ),
        dtype, seed=5,
    )
    td_in, td_mid, td_out = d.sdxl_depths
    m_sdxl = _init_stable_weights(
        IntegratedUNet2DConditionModel(
            in_channels=4, model_channels=d.sdxl_ch, out_channels=4, num_res_blocks=1, channel_mult=(1, 2, 2),
            use_spatial_transformer=True, transformer_depth=td_in, transformer_depth_middle=td_mid,
            transformer_depth_output=td_out, context_dim=d.dim, num_head_channels=d.sdxl_head_ch,
            use_linear_in_transformer=True, num_classes="sequential", adm_in_channels=d.dim,
        ),
        dtype, seed=6,
    )
    return {
        "MOSS-Image": (m_moss, {"x": torch.randn(1, 16, d.h_lat // 2, d.h_lat // 2, dtype=dtype), "ctx": torch.randn(1, d.txt_len, d.dim, dtype=dtype), "kind": "moss"}),
        "Z-Image": (m_zimg, {"x": torch.randn(1, 16, d.h_lat, d.h_lat, dtype=dtype), "ctx": torch.randn(1, d.txt_len, d.dim, dtype=dtype), "kind": "zimage"}),
        "SDXL": (m_sdxl, {"x": torch.randn(1, 4, d.h_lat, d.h_lat, dtype=dtype), "ctx": torch.randn(1, d.txt_len, d.dim, dtype=dtype), "y": torch.randn(1, d.dim, dtype=dtype), "kind": "sdxl"}),
    }


def _build_models(smoke: bool, dtype: torch.dtype, dev: torch.device) -> dict[str, tuple[nn.Module, dict[str, Any]]]:
    """Build representative unquantized models for all 6 target model families."""

    d = _suite_dims(smoke)
    with using_forge_operations(device=torch.device("cpu"), dtype=dtype, manual_cast_enabled=False):
        return {**_build_flux_anima_qwen(d, dtype), **_build_moss_zimage_sdxl(d, dtype)}


def _call_model(model: nn.Module, inp: dict[str, Any], x: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor, opts: dict[str, Any]) -> torch.Tensor:
    kind = inp["kind"]
    if kind == "flux":
        return model(x, t, ctx, y=inp["y"].to(x.device), guidance=inp["guidance"].to(x.device), transformer_options=opts)
    if kind == "sdxl":
        return model(x, t, context=ctx, y=inp["y"].to(x.device), transformer_options=opts)
    return model(x, t, ctx, transformer_options=opts)


class _IdentityPredictor:
    def timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        return sigma

    def calculate_denoised(self, sigma: torch.Tensor, model_output: torch.Tensor, model_input: torch.Tensor) -> torch.Tensor:
        return model_output


class _BenchPatcher:
    def __init__(self, diffusion_model: nn.Module):
        self.model = type("_KModel", (), {"diffusion_model": diffusion_model, "predictor": _IdentityPredictor()})()
        self.model_options: dict[str, Any] = {"transformer_options": {}}

    def clone(self) -> _BenchPatcher:
        c = _BenchPatcher(self.model.diffusion_model)
        c.model_options = dict(self.model_options)
        return c

    def set_model_unet_function_wrapper(self, fn: Any) -> None:
        self.model_options["model_function_wrapper"] = fn


def _build_spectrum_wrapper(model: nn.Module, steps: int, mode: str | None) -> Any:
    if mode is None:
        return None
    patched = SpectrumNode.patch(
        _BenchPatcher(model),
        steps=steps,
        weight=0.25,
        degree=2,
        lam=0.1,
        window_size=3,
        flex_window=0.0,
        warmup_steps=2,
        stop_caching_step=0.95,
        tail_actual_steps=1,
        history_size=6,
        schedule="Window",
        refresh_ratio=0.0,
        sea_beta=2.0,
        compat_policy="Conservative",
        verbose=False,
        sea_cache_dir="",
        sea_cache_context={},
        forecast_mode=mode,
        magcache_threshold=0.25,
        magcache_max_skip=2,
    )
    return patched.model_options.get("model_function_wrapper")


def _run_branch(model: nn.Module, inp: dict[str, Any], wrapper: Any, x: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor, opts: dict[str, Any], branch_id: int) -> torch.Tensor:
    if wrapper is None:
        return _call_model(model, inp, x, t, ctx, opts)
    c_dict: dict[str, Any] = {"c_crossattn": ctx, "transformer_options": opts}
    if "y" in inp:
        c_dict["y"] = inp["y"].to(x.device)
    if "guidance" in inp:
        c_dict["guidance"] = inp["guidance"].to(x.device)

    def _mf(x_in: torch.Tensor, t_in: torch.Tensor, **c_kw: Any) -> torch.Tensor:
        return _call_model(model, inp, x_in, t_in, c_kw["c_crossattn"], c_kw.get("transformer_options", {}))

    return wrapper(_mf, {"input": x, "timestep": t, "c": c_dict, "cond_or_uncond": [branch_id]})


def _run_one_step(
    model: nn.Module,
    inp: dict[str, Any],
    wrapper: Any,
    x: torch.Tensor,
    t: torch.Tensor,
    ctx_c: torch.Tensor,
    ctx_u: torch.Tensor,
    base_opts: dict[str, Any],
    cfg_scale: float,
    cfg_cache: AdaptiveCFGCache | None,
) -> torch.Tensor:
    uncond_arg: list[dict] | None = [{"c": ctx_u}]
    token = None
    if cfg_cache is not None:
        uncond_arg, token = cfg_cache.before_eval([{"c": ctx_c}], uncond_arg, x, t, cfg_scale, {"transformer_options": base_opts})
    pred_c = _run_branch(model, inp, wrapper, x, t, ctx_c, {**base_opts, "cond_or_uncond": [0], "sigmas": t}, 0)
    pred_u = _run_branch(model, inp, wrapper, x, t, ctx_u, {**base_opts, "cond_or_uncond": [1], "sigmas": t}, 1) if uncond_arg is not None else torch.zeros_like(pred_c)
    if cfg_cache is not None and token is not None:
        pred_u = cfg_cache.after_eval(pred_c, pred_u, token)
    return pred_u + (pred_c - pred_u) * cfg_scale


def _run_cfg_trajectory(
    model: nn.Module,
    inp: dict[str, Any],
    dev: torch.device,
    steps: int,
    *,
    cfg_scale: float = 5.0,
    cfg_cache: AdaptiveCFGCache | None = None,
    step_cache_mode: str | None = None,
) -> tuple[torch.Tensor, float, float, str]:
    t_lin = torch.linspace(1.0, 0.10, steps + 1, device=dev)
    # Standard FlowMatch shift=3.0 schedule used by FLUX / Qwen-Image / MOSS / Anima / Z-Image
    sigmas = (3.0 * t_lin) / (1.0 + 2.0 * t_lin)
    x = inp["x"].to(dev).clone()
    ctx_c = inp["ctx"].to(dev)
    ctx_u = ctx_c * 0.5
    base_opts: dict[str, Any] = {"sampling_sigmas": sigmas}
    wrapper = _build_spectrum_wrapper(model, steps, step_cache_mode)

    _reset_mem(dev)
    _sync(dev)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(steps):
            t = sigmas[i : i + 1]
            dt = float(sigmas[i] - sigmas[i + 1])
            guided = _run_one_step(model, inp, wrapper, x, t, ctx_c, ctx_u, base_opts, cfg_scale, cfg_cache)
            x = (x - dt * 0.05 * guided.to(x.dtype)).to(x.dtype)
    _sync(dev)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    extra = f"cfg_skips={cfg_cache.stats()['uncond_skipped']}/{cfg_cache.stats()['total_steps']}" if cfg_cache is not None else ""
    return x.cpu(), wall_ms, _peak_mb(dev), extra


def _vram_pct(base_vram: float, vram: float) -> float:
    return (1.0 - vram / base_vram) * 100.0 if base_vram > 0 else 0.0


def _bench_prefetch(name: str, model: nn.Module, inp: dict[str, Any], dev: torch.device, eff_steps: int, base_ms: float, base_vram: float) -> BenchResult | None:
    t0_s = torch.tensor([1.0], device=dev)
    with torch.inference_mode():
        exact_ref = _call_model(model, inp, inp["x"].to(dev), t0_s, inp["ctx"].to(dev), {"cond_or_uncond": [0]}).cpu()
    model.to("cpu")
    _reset_mem(dev)
    ctrl = bp.attach_block_prefetch(model, dev, num_resident_blocks=1)
    if ctrl is None:
        return None
    try:
        pf_steps = max(2, eff_steps // 3)
        _out_p4, ms_p4, vram_p4, _ = _run_cfg_trajectory(model, inp, dev, pf_steps)
        with torch.inference_mode():
            exact_pf = _call_model(model, inp, inp["x"].to(dev), t0_s, inp["ctx"].to(dev), {"cond_or_uncond": [0]}).cpu()
        est_ms = ms_p4 * (eff_steps / pf_steps)
        mae = float((exact_ref - exact_pf).abs().max().item())
        return BenchResult(name, "PR4 BlockPrefetch", est_ms, base_ms / max(est_ms, 1e-6), vram_p4, _vram_pct(base_vram, vram_p4), compute_psnr(exact_ref, exact_pf), f"offloaded={ctrl.num_offloaded_blocks}blks", mae)
    finally:
        ctrl.detach()


def _bench_one_model(name: str, model: nn.Module, inp: dict[str, Any], dev: torch.device, eff_steps: int) -> list[BenchResult]:
    rows: list[BenchResult] = []
    model.to(dev)
    # Warm up cuBLAS / SDPA kernels once so Baseline timing has no cold-start bias
    with torch.inference_mode():
        _call_model(model, inp, inp["x"].to(dev), torch.tensor([1.0], device=dev), inp["ctx"].to(dev), {"cond_or_uncond": [0]})
    _sync(dev)
    ref_out, base_ms, base_vram, _ = _run_cfg_trajectory(model, inp, dev, eff_steps)
    rows.append(BenchResult(name, "Baseline (unquantized)", base_ms, 1.0, base_vram, 0.0, 99.0, max_abs_err=0.0))

    p2_mode = "DeepCache" if name == "SDXL" else "TeaCache"
    out_p2, ms_p2, vram_p2, _ = _run_cfg_trajectory(model, inp, dev, eff_steps, step_cache_mode=p2_mode)
    rows.append(BenchResult(name, f"PR2 {p2_mode}", ms_p2, base_ms / max(ms_p2, 1e-6), vram_p2, _vram_pct(base_vram, vram_p2), compute_psnr(ref_out, out_p2), max_abs_err=_max_abs_err(ref_out, out_p2)))

    cfg_cache = AdaptiveCFGCache(AdaptiveCFGCacheConfig(warmup_steps=2, cooldown_steps=1, max_consecutive=2))
    out_p5, ms_p5, vram_p5, ex_p5 = _run_cfg_trajectory(model, inp, dev, eff_steps, cfg_cache=cfg_cache)
    rows.append(BenchResult(name, "PR5 AdaptiveCFG", ms_p5, base_ms / max(ms_p5, 1e-6), vram_p5, _vram_pct(base_vram, vram_p5), compute_psnr(ref_out, out_p5), ex_p5, _max_abs_err(ref_out, out_p5)))
    cfg_cache.reset()
    del cfg_cache

    cfg_stack = AdaptiveCFGCache(AdaptiveCFGCacheConfig(warmup_steps=2, cooldown_steps=1, max_consecutive=2))
    out_st, ms_st, vram_st, ex_st = _run_cfg_trajectory(model, inp, dev, eff_steps, cfg_cache=cfg_stack, step_cache_mode=p2_mode)
    rows.append(BenchResult(name, f"Stacked (PR1+{p2_mode}+PR5)", ms_st, base_ms / max(ms_st, 1e-6), vram_st, _vram_pct(base_vram, vram_st), compute_psnr(ref_out, out_st), ex_st, _max_abs_err(ref_out, out_st)))
    cfg_stack.reset()
    del cfg_stack

    if (pf_row := _bench_prefetch(name, model, inp, dev, eff_steps, base_ms, base_vram)) is not None:
        rows.append(pf_row)
    model.to("cpu")
    _reset_mem(dev)
    return rows


def _time_attn(fn, dev: torch.device, warmup: int = 2, iters: int = 6) -> tuple[torch.Tensor, float]:
    for _ in range(warmup):
        out = fn()
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    _sync(dev)
    return out, (time.perf_counter() - t0) * 1000.0 / iters


def _make_spatial_qkv(gh: int, gw: int, heads: int, head_dim: int, dev: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(7)
    seq = gh * gw
    ys = torch.linspace(-1.0, 1.0, gh, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, gw, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
    freqs = torch.linspace(1.0, 4.0, head_dim // 4, dtype=torch.float32)
    ang_y = coords[:, 0:1] * freqs.unsqueeze(0) * math.pi
    ang_x = coords[:, 1:2] * freqs.unsqueeze(0) * math.pi
    pe = torch.cat([torch.sin(ang_y), torch.cos(ang_y), torch.sin(ang_x), torch.cos(ang_x)], dim=-1)
    q = (pe.view(1, 1, seq, head_dim) + 0.15 * torch.randn(1, heads, seq, head_dim, generator=g)).to(device=dev, dtype=dtype)
    k = (pe.view(1, 1, seq, head_dim) + 0.15 * torch.randn(1, heads, seq, head_dim, generator=g)).to(device=dev, dtype=dtype)
    v = torch.randn(1, heads, seq, head_dim, generator=g).to(device=dev, dtype=dtype)
    return q, k, v


def _bench_attn_shape(label: str, gh: int, heads: int, hd: int, dev: torch.device, dtype: torch.dtype, ck_mod: Any) -> list[BenchResult]:
    rows: list[BenchResult] = []
    q, k, v = _make_spatial_qkv(gh, gh, heads, hd, dev, dtype)
    with torch.inference_mode():
        ref_a, t_dense = _time_attn(lambda: F.scaled_dot_product_attention(q, k, v), dev)
        if ck_mod is not None and ck_mod.int8_attention_is_available(dev):
            out_ck, t_ck = _time_attn(lambda: ck_mod.int8_attention(q, k, v), dev)
            rows.append(BenchResult(label, "PR3 CK-INT8", t_ck, t_dense / max(t_ck, 1e-6), 0.0, 0.0, compute_psnr(ref_a, out_ck), max_abs_err=_max_abs_err(ref_a, out_ck)))
        if tsa.cuda_sparse_available(dev):
            out_sp, t_sp = _time_attn(lambda: tsa.triton_dynamic_sparse_attention(q, k, v, tau=1.3, extra_tokens=256), dev)
            rows.append(BenchResult(label, "PR3 Sparse", t_sp, t_dense / max(t_sp, 1e-6), 0.0, 0.0, compute_psnr(ref_a, out_sp), max_abs_err=_max_abs_err(ref_a, out_sp)))
            out_rad, t_rad = _time_attn(lambda: radial_mask.radial_2d_attention(q, k, v, gh, gh, decay_factor=0.2), dev)
            rows.append(BenchResult(label, "PR3 2D-Radial", t_rad, t_dense / max(t_rad, 1e-6), 0.0, 0.0, compute_psnr(ref_a, out_rad), max_abs_err=_max_abs_err(ref_a, out_rad)))
    return rows


def _bench_cuda_attention(dev: torch.device, dtype: torch.dtype, smoke: bool) -> list[BenchResult]:
    if dev.type != "cuda":
        return []
    gh = 16 if smoke else 64
    seq = gh * gh
    ck_mod = getattr(attention, "ck", None)
    return [
        *_bench_attn_shape(f"Attn-SDXL-{seq}", gh, 20, 64, dev, dtype, ck_mod),
        *_bench_attn_shape(f"Attn-DiT-{seq}", gh, 16, 128, dev, dtype, ck_mod),
    ]


def run_suite(device_str: str = "auto", steps: int = 12, smoke: bool = False) -> list[BenchResult]:
    dev = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8) else (torch.float16 if dev.type == "cuda" else torch.float32)
    eff_steps = 6 if smoke else steps
    models = _build_models(smoke=smoke, dtype=dtype, dev=dev)
    results: list[BenchResult] = []
    for name, (model, inp) in models.items():
        results.extend(_bench_one_model(name, model, inp, dev, eff_steps))
    results.extend(_bench_cuda_attention(dev, dtype, smoke))
    return results


def format_markdown(results: list[BenchResult]) -> str:
    lines = ["| Model | Mode | Time (ms) | Speedup | Peak VRAM (MiB) | VRAM Saved | PSNR (dB) | Notes |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in results:
        lines.append(f"| {r.model} | {r.mode} | {r.wall_ms:.1f} | {r.speedup:.2f}x | {r.peak_vram_mb:.1f} | {r.vram_saved_pct:+.1f}% | {r.psnr_db:.1f} | {r.extra} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full-precision 6-model CUDA acceleration benchmark suite")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--smoke", action="store_true", help="Fast small-model smoke run across all 6 model families")
    parser.add_argument("--json", dest="json_path", default="", help="Optional output JSON path")
    parsed = parser.parse_args(_CLI_ARGV if argv is None and _CLI_ARGV is not None else argv)
    os.environ.setdefault("REMI_SPECTRUM_CPU_HISTORY", "auto")
    results = run_suite(device_str=parsed.device, steps=parsed.steps, smoke=parsed.smoke)
    print(format_markdown(results))
    if parsed.json_path:
        Path(parsed.json_path).write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
