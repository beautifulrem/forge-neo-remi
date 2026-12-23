"""Shared NVIDIA CUDA fused operator dispatch and Triton kernels for DiT/UNet models.

All helpers preserve full model weight precision (zero weight quantization) and
fall back transparently to exact PyTorch implementations on CPU, MPS, older
CUDA toolkits, or whenever disabled via environment kill switches:

- ``REMI_CUDA_FUSED_OPS=0``: disable comfy-kitchen / Triton fused ops.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, TypeGuard

import torch
import torch.nn as nn

from backend.operations import main_stream_worker, weights_manual_cast
from backend.quant_ops import ck

_FUSED_OP_CACHE: dict[tuple[str, torch.device, torch.dtype], bool] = {}

triton: Any = None
tl: Any = None
try:
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")
    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _situ_kernel(  # pragma: no cover -- GPU-only Triton kernel verified on CUDA
        y_ptr,
        out_ptr,
        n_rows,
        half_dim: tl.constexpr,
        stride_ym,
        stride_om,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_block = tl.program_id(1)
        cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (row < n_rows) & (cols < half_dim)
        row_y = y_ptr + row * stride_ym
        h = tl.load(row_y + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(row_y + half_dim + cols, mask=mask, other=0.0).to(tl.float32)
        # tanh(x) = 2 * sigmoid(2x) - 1
        tanh_g = 2.0 * tl.sigmoid(0.5 * g) - 1.0
        tanh_h = 2.0 * tl.sigmoid(0.08 * h) - 1.0
        val = (4.0 * tanh_g * tl.sigmoid(g)) * (25.0 * tanh_h)
        tl.store(out_ptr + row * stride_om + cols, val, mask=mask)

    @triton.jit
    def _rms_adaln_weighted_kernel(  # pragma: no cover -- GPU-only Triton kernel verified on CUDA
        x_ptr,
        w_ptr,
        scale_ptr,
        shift_ptr,
        out_ptr,
        d,
        scale_group,
        shift_group,
        stride_xr,
        stride_sr,
        stride_shr,
        stride_or,
        eps,
        BLOCK_D: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
    ):
        row = tl.program_id(0)
        x_base = row * stride_xr
        s_base = (row // scale_group) * stride_sr
        sh_base = (row // shift_group) * stride_shr
        o_base = row * stride_or
        sumsq = tl.zeros([BLOCK_D], dtype=tl.float32)
        for off in range(0, d, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < d
            xv = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
            sumsq += xv * xv
        rstd = tl.rsqrt(tl.sum(sumsq) / d + eps)
        for off in range(0, d, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < d
            xv = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            sv = tl.load(scale_ptr + s_base + cols, mask=mask, other=0.0).to(tl.float32)
            val = (xv * rstd * wv) * (1.0 + sv)
            if HAS_SHIFT:
                val += tl.load(shift_ptr + sh_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + o_base + cols, val, mask=mask)

    @triton.jit
    def _rms_gated_residual_kernel(  # pragma: no cover -- GPU-only Triton kernel verified on CUDA
        act_ptr,
        w_ptr,
        res_ptr,
        gate_ptr,
        out_ptr,
        d,
        gate_group,
        stride_ar,
        stride_rr,
        stride_gr,
        stride_or,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        a_base = row * stride_ar
        r_base = row * stride_rr
        g_base = (row // gate_group) * stride_gr
        o_base = row * stride_or
        sumsq = tl.zeros([BLOCK_D], dtype=tl.float32)
        for off in range(0, d, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < d
            av = tl.load(act_ptr + a_base + cols, mask=mask, other=0.0).to(tl.float32)
            sumsq += av * av
        rstd = tl.rsqrt(tl.sum(sumsq) / d + eps)
        for off in range(0, d, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < d
            av = tl.load(act_ptr + a_base + cols, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            rv = tl.load(res_ptr + r_base + cols, mask=mask, other=0.0).to(tl.float32)
            gv = tl.load(gate_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + o_base + cols, rv + gv * (av * rstd * wv), mask=mask)


def fused_ops_enabled() -> bool:
    """True unless explicitly disabled via ``REMI_CUDA_FUSED_OPS=0``."""

    return os.environ.get("REMI_CUDA_FUSED_OPS", "1") != "0"


def has_fused_ck_op(op_name: str, x: torch.Tensor, sample_args: dict[str, Any] | None = None) -> bool:
    """Whether ``comfy_kitchen`` dispatches ``op_name`` to a real non-eager kernel on CUDA."""

    if not fused_ops_enabled() or x.device.type != "cuda":
        return False
    key = (op_name, x.device, x.dtype)
    if (cached := _FUSED_OP_CACHE.get(key)) is not None:
        return cached
    if torch.compiler.is_compiling():
        return False
    kwargs = sample_args if sample_args is not None else {"x": x, "scale": x, "shift": x}
    try:
        capable = ck.registry.get_capable_backend(op_name, kwargs) != "eager"
    except Exception:
        capable = False
    _FUSED_OP_CACHE[key] = capable
    return capable


def clear_fused_op_cache() -> None:
    """Reset the backend capability cache (used by tests)."""

    _FUSED_OP_CACHE.clear()


def fused_adaln(x: torch.Tensor, norm: nn.Module, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Compute ``norm(x) * (1 + scale) + shift`` via fused ``ck.adaln`` on CUDA when eligible."""

    if (
        isinstance(norm, nn.LayerNorm)
        and norm.weight is None
        and norm.bias is None
        and norm.normalized_shape == x.shape[-1:]
        and scale.dtype == x.dtype
        and shift.dtype == x.dtype
        and has_fused_ck_op("adaln", x, {"x": x, "scale": scale, "shift": shift})
    ):
        return ck.adaln(x, scale, shift, norm.eps)
    return torch.addcmul(shift, norm(x), 1 + scale)


def _is_plain_rms_norm(norm: nn.Module, x: torch.Tensor) -> TypeGuard[nn.RMSNorm]:
    return (
        isinstance(norm, nn.RMSNorm)
        and norm.normalized_shape == x.shape[-1:]
        and not getattr(norm, "weight_function", None)
    )


def _rms_eps(norm: nn.RMSNorm) -> float:
    return norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps


def _resolve_rms_weight(norm: nn.RMSNorm, x: torch.Tensor) -> tuple[torch.Tensor, Any]:
    """Return ``(weight, stream)`` using Forge manual casting only for Forge-wrapped modules."""

    if hasattr(norm, "weight_function") and hasattr(norm, "bias_function"):
        weight, _, stream = weights_manual_cast(norm, x)
        return weight, stream
    assert norm.weight is not None
    return norm.weight.to(device=x.device, dtype=x.dtype), None


def _prep_mod_2d(mod: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """Reshape a broadcastable modulation tensor into ``(rows, D)`` plus ``rows_per_mod_row``."""

    d = x.shape[-1]
    n = x.numel() // d
    if mod.shape[-1] != d or n == 0:
        return None
    m = mod.numel() // d
    if m == n and mod.shape == x.shape:
        return mod.reshape(n, d).contiguous(), 1
    if m == 1:
        return mod.reshape(1, d).contiguous(), n
    if mod.ndim == x.ndim and mod.shape[0] == x.shape[0] and m == x.shape[0] and n % m == 0:
        return mod.reshape(m, d).contiguous(), n // m
    return None


def _can_launch_triton(x: torch.Tensor) -> bool:
    return _TRITON_AVAILABLE and fused_ops_enabled() and x.is_cuda and not torch.version.hip and x.numel() > 0 and not torch.compiler.is_compiling()


def fused_rms_adaln(x: torch.Tensor, norm: nn.Module, scale: torch.Tensor, shift: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``norm(x) * (1 + scale) [+ shift]`` via fused CUDA/Triton ops when eligible.

    Weighted ``nn.RMSNorm`` multiplies by the learned weight directly in FP32 inside
    Triton rather than folding ``weight`` into ``ck.rms_adaln``'s ``1 + scale`` offset
    (which would suffer catastrophic cancellation for small BF16 weights).
    """

    same_dtype = scale.dtype == x.dtype and (shift is None or shift.dtype == x.dtype)
    if _is_plain_rms_norm(norm, x) and same_dtype:
        if norm.weight is None:
            eff_shift = torch.zeros_like(scale) if shift is None else shift
            if has_fused_ck_op("rms_adaln", x, {"x": x, "scale": scale, "shift": eff_shift}):
                return ck.rms_adaln(x, scale, eff_shift, _rms_eps(norm))
        elif _can_launch_triton(x):  # pragma: no cover -- CUDA Triton launch verified on GPU
            scale_prep = _prep_mod_2d(scale, x)
            shift_prep = _prep_mod_2d(shift, x) if shift is not None else scale_prep
            if scale_prep is not None and shift_prep is not None:
                weight, stream = _resolve_rms_weight(norm, x)
                with main_stream_worker(weight, None, stream):
                    d = x.shape[-1]
                    n = x.numel() // d
                    x2d = x.reshape(n, d).contiguous()
                    w1d = weight.contiguous()
                    s2d, s_grp = scale_prep
                    sh2d, sh_grp = shift_prep
                    out = torch.empty_like(x2d)
                    block_d = min(triton.next_power_of_2(d), 4096)
                    _rms_adaln_weighted_kernel[(n,)](
                        x2d, w1d, s2d, sh2d, out, d, s_grp, sh_grp,
                        x2d.stride(0), s2d.stride(0), sh2d.stride(0), out.stride(0),
                        _rms_eps(norm), BLOCK_D=block_d, HAS_SHIFT=shift is not None,
                    )
                    return out.reshape(x.shape)
    normed = norm(x)
    return torch.addcmul(shift, normed, 1 + scale) if shift is not None else normed * (1 + scale)


def fused_rms_gated_residual(activation: torch.Tensor, residual: torch.Tensor, norm: nn.Module, gate: torch.Tensor) -> torch.Tensor:
    """Compute ``residual + gate * norm(activation)`` via fused CUDA/Triton ops when eligible."""

    if _is_plain_rms_norm(norm, activation) and norm.weight is not None and activation.dtype == residual.dtype == gate.dtype and activation.shape == residual.shape:
        if has_fused_ck_op("rms_gated_residual", activation, {"activation": activation, "norm_weight": norm.weight, "residual": residual, "gate": gate}):
            weight, stream = _resolve_rms_weight(norm, activation)
            with main_stream_worker(weight, None, stream):
                return ck.rms_gated_residual(activation, weight, residual, gate, _rms_eps(norm))
        if _can_launch_triton(activation) and (gate_prep := _prep_mod_2d(gate, activation)) is not None:  # pragma: no cover -- CUDA Triton launch verified on GPU
            weight, stream = _resolve_rms_weight(norm, activation)
            with main_stream_worker(weight, None, stream):
                d = activation.shape[-1]
                n = activation.numel() // d
                a2d = activation.reshape(n, d).contiguous()
                r2d = residual.reshape(n, d).contiguous()
                w1d = weight.contiguous()
                g2d, g_grp = gate_prep
                out = torch.empty_like(a2d)
                block_d = min(triton.next_power_of_2(d), 4096)
                _rms_gated_residual_kernel[(n,)](
                    a2d, w1d, r2d, g2d, out, d, g_grp,
                    a2d.stride(0), r2d.stride(0), g2d.stride(0), out.stride(0),
                    _rms_eps(norm), BLOCK_D=block_d,
                )
                return out.reshape(activation.shape)
    return residual + gate * norm(activation)


def fused_situ(y: torch.Tensor) -> torch.Tensor:
    """Single-pass Triton ``situ(hidden, gate)`` on CUDA for MOSS-Image BF16/FP16 FFNs."""

    last_dim = y.shape[-1]
    if _can_launch_triton(y) and last_dim % 2 == 0 and last_dim > 0:  # pragma: no cover -- CUDA Triton launch verified on GPU
        half_dim = last_dim // 2
        y2d = y.reshape(-1, last_dim).contiguous()
        n_rows = y2d.shape[0]
        out = torch.empty((n_rows, half_dim), dtype=y.dtype, device=y.device)
        block_n = 1024 if half_dim >= 1024 else triton.next_power_of_2(half_dim)
        grid = (n_rows, triton.cdiv(half_dim, block_n))
        _situ_kernel[grid](y2d, out, n_rows, half_dim, y2d.stride(0), out.stride(0), BLOCK_N=block_n)
        return out.reshape(*y.shape[:-1], half_dim)
    hidden, gate = y.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))
