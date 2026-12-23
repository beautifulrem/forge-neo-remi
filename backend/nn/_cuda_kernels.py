"""CUDA Triton fused ``WanVAE.RMS_norm`` (+ optional ``SiLU``) kernels for decoder inference.

Optional dependency safe: ``triton`` is imported lazily on first eligible CUDA call;
on MPS, CPU, or environments without Triton, all helpers return ``None`` and the
standard PyTorch reference path executes unchanged.
"""

from __future__ import annotations

import contextlib
import os
import threading

import torch

_LOCK = threading.Lock()
_WAN_RMS_KERNEL = None
_WAN_RMS_NHWC_KERNEL = None
_WAN_RMS_FAILED = False
_WAN_DEC_TLS = threading.local()


@contextlib.contextmanager
def activate_wan_decoder_norm():
    prev = getattr(_WAN_DEC_TLS, "active", False)
    _WAN_DEC_TLS.active = True
    try:
        yield
    finally:
        _WAN_DEC_TLS.active = prev


def is_wan_decoder_active() -> bool:
    return bool(getattr(_WAN_DEC_TLS, "active", False))


def _get_wan_rms_kernels():
    global _WAN_RMS_KERNEL, _WAN_RMS_NHWC_KERNEL, _WAN_RMS_FAILED
    # ROCm tensors also report device.type "cuda", but the kernels call NVIDIA's libdevice.
    if torch.version.hip:
        return None, None
    if _WAN_RMS_KERNEL is not None or _WAN_RMS_FAILED:
        return _WAN_RMS_KERNEL, _WAN_RMS_NHWC_KERNEL
    with _LOCK:
        if _WAN_RMS_KERNEL is not None or _WAN_RMS_FAILED:
            return _WAN_RMS_KERNEL, _WAN_RMS_NHWC_KERNEL
        try:
            import triton  # type: ignore
            import triton.language as tl  # type: ignore

            @triton.jit
            def _wan_rms_norm_nchw_bf16_kernel(x_ptr, g_ptr, out_ptr, C: tl.constexpr, S, scale, BLOCK_S: tl.constexpr, APPLY_SILU: tl.constexpr):
                pid_s = tl.program_id(0)
                pid_b = tl.program_id(1)
                s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
                s_mask = s_offs < S
                base = pid_b * C * S
                ss = tl.zeros((BLOCK_S,), dtype=tl.float32)
                for c in range(C):
                    v = tl.load(x_ptr + base + c * S + s_offs, mask=s_mask, other=0.0).to(tl.float32)
                    ss += v * v
                norm = tl.extra.cuda.libdevice.sqrt(ss)
                denom = tl.where(norm < 1e-12, 1e-12, norm).to(tl.bfloat16).to(tl.float32)
                for c in range(C):
                    v = tl.load(x_ptr + base + c * S + s_offs, mask=s_mask, other=0.0).to(tl.float32)
                    g = tl.load(g_ptr + c).to(tl.float32)
                    a = tl.div_rn(v, denom).to(tl.bfloat16).to(tl.float32)
                    b = (a * scale).to(tl.bfloat16).to(tl.float32)
                    y = (b * g).to(tl.bfloat16)
                    if APPLY_SILU:
                        yf = y.to(tl.float32)
                        y = tl.div_rn(yf, 1.0 + tl.extra.cuda.libdevice.exp(-yf)).to(tl.bfloat16)
                    tl.store(out_ptr + base + c * S + s_offs, y, mask=s_mask)

            @triton.jit
            def _wan_rms_norm_nhwc_bf16_kernel(x_ptr, g_ptr, out_ptr, C: tl.constexpr, BLOCK_C: tl.constexpr, scale, APPLY_SILU: tl.constexpr):
                row = tl.program_id(0)
                c_offs = tl.arange(0, BLOCK_C)
                c_mask = c_offs < C
                off = row * C + c_offs
                v = tl.load(x_ptr + off, mask=c_mask, other=0.0).to(tl.float32)
                g = tl.load(g_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                norm = tl.extra.cuda.libdevice.sqrt(tl.sum(v * v, axis=0))
                denom = tl.where(norm < 1e-12, 1e-12, norm).to(tl.bfloat16).to(tl.float32)
                a = tl.div_rn(v, denom).to(tl.bfloat16).to(tl.float32)
                b = (a * scale).to(tl.bfloat16).to(tl.float32)
                y = (b * g).to(tl.bfloat16)
                if APPLY_SILU:
                    yf = y.to(tl.float32)
                    y = tl.div_rn(yf, 1.0 + tl.extra.cuda.libdevice.exp(-yf)).to(tl.bfloat16)
                tl.store(out_ptr + off, y, mask=c_mask)

            _WAN_RMS_KERNEL = (triton, _wan_rms_norm_nchw_bf16_kernel)
            _WAN_RMS_NHWC_KERNEL = (triton, _wan_rms_norm_nhwc_bf16_kernel)
        except Exception:
            _WAN_RMS_FAILED = True
            return None, None
        return _WAN_RMS_KERNEL, _WAN_RMS_NHWC_KERNEL


def _is_channels_last_tensor(x: torch.Tensor) -> bool:
    if x.ndim == 5:
        return x.is_contiguous(memory_format=torch.channels_last_3d) and (x.shape[1] == 1 or x.stride(1) == 1)
    if x.ndim == 4:
        return x.is_contiguous(memory_format=torch.channels_last) and (x.shape[1] == 1 or x.stride(1) == 1)
    return False


def cuda_wan_rms_norm_bf16(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    *,
    apply_silu: bool = False,
) -> torch.Tensor | None:
    """Fused single-kernel CUDA Triton ``WanVAE.RMS_norm`` (with optional ``SiLU``) on BF16.

    Supports both ``channels_last_3d``/``channels_last`` (bitwise-exact single contiguous pass
    over ``C``) and ``NCHW`` (spatial-tiled pass for ``S >= 16384``). Set
    ``REMI_CUDA_WAN_RMS_NORM=0`` to force the reference path.
    """
    if os.environ.get("REMI_CUDA_WAN_RMS_NORM", "1") == "0":
        return None
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    if type(x) is not torch.Tensor or x.device.type != "cuda" or x.dtype != torch.bfloat16 or x.ndim < 3 or x.numel() <= 0:
        return None
    b, c = x.shape[0], x.shape[1]
    if c <= 0 or c > 512 or gamma.shape != (c,) + (1,) * (x.ndim - 2):
        return None
    nchw_loaded, nhwc_loaded = _get_wan_rms_kernels()
    if nchw_loaded is None or nhwc_loaded is None:
        return None
    g = gamma.to(device=x.device, dtype=torch.bfloat16).reshape(c).contiguous()
    if _is_channels_last_tensor(x):
        triton, kernel = nhwc_loaded
        mem_fmt = torch.channels_last_3d if x.ndim == 5 else torch.channels_last
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device, memory_format=mem_fmt)
        rows = x.numel() // c
        bc = triton.next_power_of_2(c)
        kernel[(rows,)](x, g, out, C=c, BLOCK_C=bc, scale=float(scale), APPLY_SILU=apply_silu, num_warps=4)
        return out
    xc = x.contiguous()
    s = xc.numel() // (b * c)
    if s < 16384:
        return None
    triton, kernel = nchw_loaded
    out = torch.empty_like(xc)
    kernel[(triton.cdiv(s, 128), b)](xc, g, out, C=c, S=s, scale=float(scale), BLOCK_S=128, APPLY_SILU=apply_silu, num_warps=4)
    return out
