"""Repeatable SVDQuant (Nunchaku) W4A4 linears.

Nunchaku's W4A4 kernels compute the low-rank branch's down projection (``x @ lora_down``) inside the
activation-quantization kernel and inside the GEMM epilogue that quantizes the next layer's input:
every thread block adds its slice of the input channels into the fp32 ``lora_act`` buffer with
``red.relaxed.gpu.global.add.f32`` (``src/kernels/zgemm/lora.cuh`` ``reduce_lora_act``). The blocks
finish in a different order on every run, so the sum rounds differently, the next 4-bit activation
quantization flips some levels, and the same seed gives a visibly different image (Nunchaku FAQ:
"Why do the same seeds produce slightly different images").

This module recomputes that buffer with one ordinary GEMM (``x.float() @ lora_down.T``, deterministic
in cuBLAS) and scatters it into the kernel's packed layout, which the kernel itself reports once: it is
run on an input whose low-rank product is ``m * rank + r`` at row ``m``, rank ``r`` (small integers,
exact in bf16 and fp32), so the value found at each packed position names the entry stored there.
Everything else (quantization, the 4-bit GEMM, the LoRA-up epilogue) already runs in a fixed order.
"""

from __future__ import annotations

import torch

_ORDER: dict[tuple, torch.Tensor] = {}
_MAX_ROWS = 1 << 16
"""bf16 holds the row code (``row // 256``, ``row % 256``) exactly up to 65536 rows"""
_LEARN_ROWS = 8192
_PAD = 256


def _ops():
    from nunchaku.lora.flux.nunchaku_converter import pack_lowrank_weight, unpack_lowrank_weight
    from nunchaku.ops.quantize import svdq_quantize_w4a4_act_fuse_lora_cuda

    return svdq_quantize_w4a4_act_fuse_lora_cuda, pack_lowrank_weight, unpack_lowrank_weight


@torch.no_grad()
def lora_act_order(rows: int, rank: int, fp4: bool, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    """For a packed ``lora_act`` buffer of ``rows`` (a multiple of 256) x ``rank``: the index into the
    row-major ``[rows, rank]`` product that each packed position holds, or None past ``_MAX_ROWS``."""
    if rows > _MAX_ROWS or rows * rank >= 1 << 24:
        return None
    key = (rank, bool(fp4), dtype, str(device))
    order = _ORDER.get(key)
    if order is None or order.numel() < rows * rank:
        quantize, pack, _ = _ops()
        n = max(rows, _LEARN_ROWS if order is None else 2 * order.numel() // rank)
        n = min(-(-n // _PAD) * _PAD, _MAX_ROWS)
        channels = 256
        m = torch.arange(n, device=device)
        x = torch.zeros(n, channels, dtype=dtype, device=device)
        x[:, 0] = (m // 256).to(dtype)
        x[:, 1] = (m % 256).to(dtype)
        x[:, 2] = 1
        down = torch.zeros(rank, channels, dtype=dtype, device=device)
        down[:, 0] = 256 * rank
        down[:, 1] = rank
        down[:, 2] = torch.arange(rank, device=device).to(dtype)
        smooth = torch.ones(channels, dtype=dtype, device=device)
        _, _, act = quantize(x, lora_down=pack(down, down=True), smooth=smooth, fp4=bool(fp4), pad_size=_PAD)
        order = act.flatten().round().long()
        positions = torch.arange(n * rank, device=device)
        if not torch.equal(torch.sort(order).values, positions):
            raise RuntimeError("the Nunchaku lora_act layout is not a permutation of [rows, rank]")
        # a shorter buffer must be a prefix of this one: each 256-row slab stays in place
        if not torch.equal(order // (_PAD * rank), positions // (_PAD * rank)):
            raise RuntimeError("the Nunchaku lora_act layout interleaves rows across 256-row slabs")
        _ORDER[key] = order
    order = order[: rows * rank]
    return order


@torch.no_grad()
def fill_lora_act(lora_act: torch.Tensor, x: torch.Tensor, proj_down: torch.Tensor, fp4: bool) -> bool:
    """Overwrite the kernel's ``lora_act`` (``[rows_padded, rank]`` fp32, packed) with ``x @ down.T``
    summed in a fixed order. ``x`` is the 2-D input the kernel saw. False when the shape is out of range."""
    rows, rank = lora_act.shape
    order = lora_act_order(rows, rank, fp4, x.dtype, x.device)
    if order is None:
        return False
    _, _, unpack = _ops()
    down = unpack(proj_down, down=True)  # [rank, in_features]
    product = torch.zeros(rows, rank, dtype=torch.float32, device=x.device)
    torch.matmul(x.float(), down.float().t(), out=product[: x.shape[0]])
    lora_act.view(-1).copy_(product.view(-1)[order])
    return True


def quantize(linear, x: torch.Tensor, pad_size: int = 256):
    """``SVDQW4A4Linear.quantize`` with a repeatable low-rank activation."""
    quantize_kernel, _, _ = _ops()
    fp4 = linear.precision == "nvfp4"
    quantized_x, ascales, lora_act = quantize_kernel(x, lora_down=linear.proj_down, smooth=linear.smooth_factor, fp4=fp4, pad_size=pad_size)
    fill_lora_act(lora_act, x, linear.proj_down, fp4)
    return quantized_x, ascales, lora_act


def fused_gelu_mlp(x: torch.Tensor, fc1, fc2, pad_size: int = 256) -> torch.Tensor:
    """``nunchaku.ops.fused.fused_gelu_mlp`` with repeatable low-rank activations: the fc1 GEMM also
    writes its GELU output, from which fc2's low-rank activation is recomputed (the epilogue sums it
    with the same block-order atomics)."""
    from nunchaku.ops.gemm import svdq_gemm_w4a4_cuda

    batch_size, seq_len, channels = x.shape
    x = x.view(batch_size * seq_len, channels)
    quantized_x, ascales, lora_act = quantize(fc1, x, pad_size)
    rows = quantized_x.shape[0]
    fp4 = fc1.precision == "nvfp4"
    qout_act = torch.empty(rows, fc1.out_features // 2, dtype=torch.uint8, device=x.device)
    if fp4:
        qout_ascales = torch.empty(fc1.out_features // 16, rows, dtype=torch.float8_e4m3fn, device=x.device)
    else:
        qout_ascales = torch.empty(fc1.out_features // 64, rows, dtype=x.dtype, device=x.device)
    qout_lora_act = torch.empty(rows, fc2.proj_down.shape[1], dtype=torch.float32, device=x.device)
    hidden = torch.empty(batch_size * seq_len, fc1.out_features, dtype=x.dtype, device=x.device)
    svdq_gemm_w4a4_cuda(
        act=quantized_x,
        wgt=fc1.qweight,
        out=hidden,
        qout=qout_act,
        ascales=ascales,
        wscales=fc1.wscales,
        oscales=qout_ascales,
        lora_act_in=lora_act,
        lora_up=fc1.proj_up,
        lora_down=fc2.proj_down,
        lora_act_out=qout_lora_act,
        bias=fc1.bias,
        smooth_factor=fc2.smooth_factor,
        fp4=fp4,
        alpha=fc1.wtscale,
        wcscales=fc1.wcscales,
    )
    fill_lora_act(qout_lora_act, hidden, fc2.proj_down, fp4)
    output = torch.empty(batch_size * seq_len, fc2.out_features, dtype=x.dtype, device=x.device)
    output = fc2.forward_quant(qout_act, qout_ascales, qout_lora_act, output=output)
    return output.view(batch_size, seq_len, -1)
