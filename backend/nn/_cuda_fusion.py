"""Triton kernel for MOSS-Image's FFN activation on NVIDIA GPUs.

It runs the activation in one pass and falls back to plain PyTorch on CPU, MPS,
AMD, without Triton, under ``torch.compile``, or with ``REMI_CUDA_FUSED_OPS=0``.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

import torch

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


def _can_launch_triton(x: torch.Tensor) -> bool:
    return _TRITON_AVAILABLE and os.environ.get("REMI_CUDA_FUSED_OPS", "1") != "0" and x.is_cuda and not torch.version.hip and x.numel() > 0 and not torch.compiler.is_compiling()


def fused_situ(y: torch.Tensor) -> torch.Tensor:
    """Single-pass Triton ``situ(hidden, gate)`` on CUDA for MOSS-Image BF16/FP16 FFNs."""

    last_dim = y.shape[-1]
    if _can_launch_triton(y) and last_dim % 2 == 0:  # pragma: no cover -- CUDA Triton launch verified on GPU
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
