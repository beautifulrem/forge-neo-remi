"""Repeatable SVDQuant (Nunchaku) W4A4 inference.

Nunchaku's W4A4 kernels compute the low-rank branch's down projection (``x @ lora_down``) inside the
activation-quantization kernel, and inside the GEMM epilogue that quantizes the next layer's input
(the fused GELU MLP): every thread block adds its slice of the input channels into the fp32
``lora_act`` buffer with ``red.relaxed.gpu.global.add.f32`` (``src/kernels/zgemm/lora.cuh``
``reduce_lora_act``). The blocks finish in a different order on every run, so the sums round
differently, the next 4-bit activation quantization flips some levels, and one seed gives a visibly
different image each time (Nunchaku FAQ: "Why do the same seeds produce slightly different images").

``install`` wraps the two kernel entry points: after the kernel ran, the buffer is recomputed with one
ordinary GEMM (``x @ lora_down.T`` in fp32, the same every run) and scattered into the kernel's packed
layout. The layout is read from the kernel itself, once per rank / precision / dtype: it is run on inputs
whose low-rank product is the row index, then the column index (sums of numbers up to 256, exact in bf16,
fp16 and fp32), so the values found at each packed position name the entry stored there. Quantization, the 4-bit GEMM and the
LoRA-up epilogue already run in a fixed order. Nunchaku's C++ Flux engine calls the kernels from C++
and is not covered.
"""

from __future__ import annotations

import inspect
import sys
from typing import Callable

import torch

_ORDER: dict[tuple, torch.Tensor] = {}
_POSITION: dict[tuple, torch.Tensor] = {}
_MAX_ROWS = 1 << 16
"""the row code (``row // 256``, ``row % 256``) is exact in bf16 up to 65536 rows"""
_LEARN_ROWS = 8192
_PAD = 256
_QUANTIZE = "svdq_quantize_w4a4_act_fuse_lora_cuda"
_GEMM = "svdq_gemm_w4a4_cuda"


def _ops():
    from nunchaku.lora.flux.nunchaku_converter import pack_lowrank_weight, unpack_lowrank_weight
    from nunchaku.ops import quantize

    stock = getattr(quantize, _QUANTIZE)
    return getattr(stock, "__wrapped__", stock), pack_lowrank_weight, unpack_lowrank_weight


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
        r = torch.arange(rank, device=device)
        x = torch.zeros(n, channels, dtype=dtype, device=device)
        x[:, 0] = (m // 256).to(dtype)
        x[:, 1] = (m % 256).to(dtype)
        x[:, 2] = 1
        x[:, 3] = 256
        smooth = torch.ones(channels, dtype=dtype, device=device)

        def packed(columns: dict[int, torch.Tensor]) -> torch.Tensor:
            down = torch.zeros(rank, channels, dtype=dtype, device=device)
            for c, value in columns.items():
                down[:, c] = value.to(dtype) if isinstance(value, torch.Tensor) else value
            _, _, act = quantize(x, lora_down=pack(down, down=True), smooth=smooth, fp4=bool(fp4), pad_size=_PAD)
            return act.flatten().round().long()

        # two passes, each term at most 256: one code ``row * rank + r`` overflowed bf16's 8-bit mantissa past
        # rank 256 (a Qwen-Image qkv layer is 32 + 3 x the LoRA rank) and fp16's range from rank 256
        rows_code = packed({0: 256, 1: 1})  # row index
        cols_code = packed({2: r % 256, 3: r // 256})  # column index
        order = rows_code * rank + cols_code
        positions = torch.arange(n * rank, device=device)
        if not torch.equal(torch.sort(order).values, positions):
            raise RuntimeError("the Nunchaku lora_act layout is not a permutation of [rows, rank]")
        # a shorter buffer must be a prefix of this one: each 256-row slab stays in place
        if not torch.equal(order // (_PAD * rank), positions // (_PAD * rank)):
            raise RuntimeError("the Nunchaku lora_act layout interleaves rows across 256-row slabs")
        _ORDER[key] = order
        _POSITION.pop(key, None)
    return order[: rows * rank]


def lora_act_positions(rows: int, rank: int, fp4: bool, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    """The inverse of ``lora_act_order``: the packed position of each entry of the row-major ``[rows, rank]``
    product (a prefix of it covers the leading rows, as each 256-row slab stays in place)."""
    order = lora_act_order(rows, rank, fp4, dtype, device)
    if order is None:
        return None
    key = (rank, bool(fp4), dtype, str(device))
    full = _ORDER[key]
    position = _POSITION.get(key)
    if position is None or position.numel() != full.numel():
        position = torch.empty_like(full)
        position[full] = torch.arange(full.numel(), device=full.device)
        _POSITION[key] = position
    return position[: rows * rank]


def _product(x: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """``x @ down.T`` accumulated and returned in fp32."""
    try:
        return torch.mm(x, down.t(), out_dtype=torch.float32)
    except (TypeError, RuntimeError, NotImplementedError):
        return x.float() @ down.float().t()


@torch.no_grad()
def fill_lora_act(lora_act: torch.Tensor, x: torch.Tensor, lora_down: torch.Tensor, fp4: bool) -> bool:
    """Overwrite the kernel's ``lora_act`` (``[rows_padded, rank]`` fp32, packed) with ``x @ down.T``
    summed in a fixed order. ``x`` is the 2-D input the kernel saw (at most ``rows_padded`` rows).
    False when the shape is out of range and the kernel's own sums stay."""
    rows, rank = lora_act.shape
    position = lora_act_positions(rows, rank, fp4, x.dtype, x.device)
    if position is None:
        return False
    _, _, unpack = _ops()
    down = unpack(lora_down, down=True)  # [rank, in_features]
    product = _product(x[:rows], down)
    flat = lora_act.view(-1)
    if product.shape[0] < rows:
        flat.zero_()  # the padded rows' entries
    # scattered straight into the packed layout: one kernel per layer, not a zeroed copy, a gather and a copy
    flat.index_copy_(0, position[: product.numel()], product.reshape(-1))
    return True


def _glu(x: torch.Tensor, chunk: bool) -> torch.Tensor:
    """The kernel's fused SwiGLU input ``up * silu(gate)``, rounded to the input dtype as it is: pairs
    ``[up0, gate0, up1, gate1, ...]``, or a diffusers row ``[up | gate]`` with ``chunk``."""
    up, gate = x.chunk(2, dim=-1) if chunk else (x[:, 0::2], x[:, 1::2])
    silu = torch.nn.functional.silu(gate.float()).to(x.dtype)
    return (up.float() * silu.float()).to(x.dtype)


def _names(stock: Callable) -> tuple[str, ...]:
    """The kernel entry point's parameter names, in order (all positional-or-keyword)."""
    parameters = inspect.signature(stock).parameters.values()
    if any(p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) for p in parameters):
        raise TypeError(f"{getattr(stock, '__name__', stock)}: unexpected parameter kinds")
    return tuple(p.name for p in parameters)


def _arguments(names: tuple[str, ...], args: tuple, kwargs: dict) -> dict:
    """The call's arguments by name, defaults left out (each one read here defaults to None or False):
    ``inspect.Signature.bind`` on each of the few hundred calls per step cost more than a kernel launch."""
    a = dict(zip(names, args))
    a.update(kwargs)
    return a


def repeatable_quantize(stock: Callable, enabled: Callable[[], bool]) -> Callable:
    """``svdq_quantize_w4a4_act_fuse_lora_cuda`` whose low-rank activation is summed in a fixed order."""
    names = _names(stock)

    def quantize(*args, **kwargs):
        result = stock(*args, **kwargs)
        if not enabled():
            return result
        a = _arguments(names, args, kwargs)
        if a.get("lora_down") is None:
            return result
        x = a["input"]
        x = x.reshape(-1, x.shape[-1])
        if a.get("fuse_glu"):
            x = _glu(x, bool(a.get("glu_chunk")))
        fill_lora_act(result[2], x, a["lora_down"], bool(a.get("fp4")))
        return result

    quantize.__wrapped__ = stock
    return quantize


def repeatable_gemm(stock: Callable, enabled: Callable[[], bool]) -> Callable:
    """``svdq_gemm_w4a4_cuda`` whose epilogue low-rank activation for the next layer (``lora_down`` /
    ``lora_act_out``, the fused GELU MLP) is recomputed from the activation the epilogue wrote to ``out``."""
    names = _names(stock)

    def gemm(*args, **kwargs):
        if not enabled():
            return stock(*args, **kwargs)
        a = _arguments(names, args, kwargs)
        lora_down, lora_act_out = a.get("lora_down"), a.get("lora_act_out")
        # the epilogue writes `out` beside the quantized `qout` only on the quantize-for-the-next-layer path
        if lora_down is None or lora_act_out is None or a.get("qout") is None or a.get("oscales") is None:
            return stock(*args, **kwargs)
        if a.get("out") is None:
            act, wgt = a["act"], a["wgt"]
            dtype = a["lora_up"].dtype if a.get("lora_up") is not None else torch.bfloat16
            a["out"] = torch.empty(act.shape[0], wgt.shape[0], dtype=dtype, device=act.device)
        result = stock(**a)
        fill_lora_act(lora_act_out, a["out"], lora_down, bool(a.get("fp4")))
        return result

    gemm.__wrapped__ = stock
    return gemm


def install(enabled: Callable[[], bool]) -> None:
    """Route Nunchaku's quantize / GEMM entry points through the repeatable wrappers, in
    ``nunchaku.ops`` and in every loaded ``nunchaku`` / ``backend`` module that imported them by name.
    ``enabled`` is read on every call (the setting can change between jobs)."""
    from nunchaku.ops import gemm, quantize

    stocks = {}
    for module, name, wrap in ((quantize, _QUANTIZE, repeatable_quantize), (gemm, _GEMM, repeatable_gemm)):
        current = getattr(module, name)
        stock = getattr(current, "__wrapped__", current)
        stocks[name] = (stock, wrap(stock, enabled))
    for module_name, module in list(sys.modules.items()):
        if module is None or not (module_name == "nunchaku" or module_name.startswith(("nunchaku.", "backend."))):
            continue
        for name, (stock, wrapped) in stocks.items():
            current = getattr(module, name, None)
            if current is not None and getattr(current, "__wrapped__", current) is stock:
                setattr(module, name, wrapped)
