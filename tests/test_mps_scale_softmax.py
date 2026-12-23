"""Regression tests for bitwise-exact MPS Metal fused scale+softmax in attention_basic."""

from __future__ import annotations

import pytest
import torch

from backend.attention import attention_basic
from backend.nn import _mps_kernels

MPS_ONLY = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")


@MPS_ONLY
@pytest.mark.parametrize(
    "shape",
    [
        (16, 16, 192),  # non-128-multiple cols tail
        (16, 1024, 1024),  # 512x512 SA
        (16, 2240, 2240),  # 896x640 SA (non-128-multiple cols=2240)
        (16, 2304, 512),  # 768x768 CA
        (16, 2304, 2304),  # 768x768 SA
    ],
)
def test_scale_softmax_bitwise_exact_on_attention_shapes(shape):
    dev = torch.device("mps")
    torch.manual_seed(shape[1] + shape[2])
    scale = 128**-0.5
    raw = (torch.randn(shape, device=dev, dtype=torch.bfloat16) * 11.3).to(torch.bfloat16)
    with torch.no_grad():
        ref = (raw * scale).softmax(dim=-1)
        out = raw.clone()
        assert _mps_kernels.mps_scale_softmax_inplace_bf16(out, scale) is True
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@MPS_ONLY
@pytest.mark.parametrize("cols", [192, 256])
def test_scale_softmax_edge_cases_match_pytorch_bitwise(cols):
    dev = torch.device("mps")
    torch.manual_seed(7 + cols)
    scale = 128**-0.5
    x = (torch.randn(16, 16, cols, device=dev, dtype=torch.bfloat16) * 5.0).to(torch.bfloat16)
    x[0, 0, cols - 5] = float("nan")
    x[0, 1, cols - 3] = float("inf")
    x[0, 2, :] = float("-inf")
    x[0, 3, :] = 0.0
    x[0, 4, :] = -0.0
    x[0, 5, 0] = 100.0
    x[0, 5, 1:] = -100.0
    x[0, 6, 10] = float("inf")
    x[0, 6, cols - 5] = float("inf")

    with torch.no_grad():
        ref = (x * scale).softmax(dim=-1)
        out = x.clone()
        assert _mps_kernels.mps_scale_softmax_inplace_bf16(out, scale) is True

    assert torch.equal(torch.isnan(out), torch.isnan(ref))
    finite = ~torch.isnan(ref)
    assert torch.equal(out[finite].view(torch.int16), ref[finite].view(torch.int16))


@MPS_ONLY
def test_attention_basic_integration_parity_and_mask_fallback(monkeypatch):
    dev = torch.device("mps")
    torch.manual_seed(11)
    q = torch.randn(1, 16, 256, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 256, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 256, 128, device=dev, dtype=torch.bfloat16)

    called: list[int] = []
    orig_fn = _mps_kernels.mps_scale_softmax_inplace_bf16

    def _spy(sim, scale):
        called.append(sim.shape[-1])
        return orig_fn(sim, scale)

    monkeypatch.setattr(_mps_kernels, "mps_scale_softmax_inplace_bf16", _spy)
    anima_opts = {"remi_mps_scale_softmax": True}

    with torch.no_grad():
        # Unscoped non-Anima callers default to reference path.
        monkeypatch.delenv("REMI_MPS_SCALE_SOFTMAX", raising=False)
        y_unscoped = attention_basic(q, k, v, 16, skip_reshape=True)
        assert called == []

        monkeypatch.setenv("REMI_MPS_SCALE_SOFTMAX", "0")
        y_ref = attention_basic(q, k, v, 16, skip_reshape=True, transformer_options=anima_opts)
        assert torch.equal(y_unscoped.view(torch.int16), y_ref.view(torch.int16))

        called.clear()
        monkeypatch.setenv("REMI_MPS_SCALE_SOFTMAX", "1")
        y_fast = attention_basic(q, k, v, 16, skip_reshape=True, transformer_options=anima_opts)
        assert called == [256]
        assert torch.equal(y_fast.view(torch.int16), y_ref.view(torch.int16))

        # Masked attention and fp32 attn_precision must keep exact reference behavior.
        mask = torch.ones(1, 1, 256, 256, device=dev, dtype=torch.bool)
        mask[:, :, :, 128:] = False
        monkeypatch.setenv("REMI_MPS_SCALE_SOFTMAX", "0")
        y_mask_ref = attention_basic(q, k, v, 16, mask=mask, skip_reshape=True, transformer_options=anima_opts)
        y_fp32_ref = attention_basic(q, k, v, 16, attn_precision=torch.float32, skip_reshape=True, transformer_options=anima_opts)
        monkeypatch.setenv("REMI_MPS_SCALE_SOFTMAX", "1")
        y_mask_fast = attention_basic(q, k, v, 16, mask=mask, skip_reshape=True, transformer_options=anima_opts)
        y_fp32_fast = attention_basic(q, k, v, 16, attn_precision=torch.float32, skip_reshape=True, transformer_options=anima_opts)
        assert torch.equal(y_mask_fast.view(torch.int16), y_mask_ref.view(torch.int16))
        assert torch.equal(y_fp32_fast.view(torch.int16), y_fp32_ref.view(torch.int16))


@MPS_ONLY
def test_scale_softmax_guards_and_compile_fallback(monkeypatch):
    dev = torch.device("mps")
    sim = torch.randn(16, 16, 256, device=dev, dtype=torch.bfloat16)

    monkeypatch.setenv("REMI_MPS_SCALE_SOFTMAX", "0")
    assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim, 0.1) is False
    monkeypatch.delenv("REMI_MPS_SCALE_SOFTMAX", raising=False)

    with torch.enable_grad():
        assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim, 0.1) is False

    assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim.float(), 0.1) is False
    assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim.cpu(), 0.1) is False
    assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim.transpose(1, 2), 0.1) is False
    assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim[:, :, :254].contiguous(), 0.1) is False
    assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim[:, :, :64].contiguous(), 0.1) is False
    assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim[:8].contiguous(), 0.1) is False
    unaligned = torch.randn(16 * 16 * 256 + 1, device=dev, dtype=torch.bfloat16)[1:].view(16, 16, 256)
    assert _mps_kernels.mps_scale_softmax_inplace_bf16(unaligned, 0.1) is False
    assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim, float("nan")) is False
    assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim, True) is False

    monkeypatch.setattr(_mps_kernels, "_LIB_CACHE", {})
    monkeypatch.setattr(torch.mps, "compile_shader", lambda _src: (_ for _ in ()).throw(RuntimeError("boom")))
    with torch.no_grad():
        assert _mps_kernels.mps_scale_softmax_inplace_bf16(sim, 0.1) is False
        assert _mps_kernels._LIB_CACHE["scale_softmax"] is None


@MPS_ONLY
@pytest.mark.parametrize(
    "shape",
    [
        (10, 1024, 1024),  # SDXL UNet 10-head SA shape
        (24, 1024, 1024),  # Flux / Qwen 24-head SA shape
        (20, 4096, 128),  # SDXL / DiT cross-attn shape
    ],
)
def test_other_model_attention_shapes_bitwise_exact(shape):
    dev = torch.device("mps")
    torch.manual_seed(shape[0] * 100 + shape[2])
    raw = (torch.randn(shape, device=dev, dtype=torch.bfloat16) * 4.0).to(torch.bfloat16)
    scale = 64**-0.5
    with torch.no_grad():
        ref = (raw * scale).softmax(dim=-1)
        out = raw.clone()
        assert _mps_kernels.mps_scale_softmax_inplace_bf16(out, scale) is True
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
