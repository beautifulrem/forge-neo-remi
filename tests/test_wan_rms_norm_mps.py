"""Regression tests for bitwise-exact WanVAE RMS_norm MPS Metal fast path."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from backend.nn import _mps_kernels
from backend.nn.wan_vae import RMS_norm

MPS_ONLY = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")


@MPS_ONLY
@pytest.mark.parametrize(
    "shape",
    [
        (1, 96, 1, 196, 768),  # WanVAE decode strip (S % 4 == 0)
        (1, 384, 96, 96),  # WanVAE 4D attention norm
        (2, 192, 1, 33, 31),  # Batched non-multiple-of-4 scalar path
    ],
)
def test_wan_rms_norm_bitwise_exact_including_signed_zero_and_zero_norm(shape, monkeypatch):
    dev = torch.device("mps")
    torch.manual_seed(shape[1] + shape[-1])
    images = len(shape) == 4
    mod = RMS_norm(shape[1], channel_first=True, images=images, bias=False).to(dev, dtype=torch.bfloat16)
    with torch.no_grad():
        mod.gamma.normal_(1.0, 0.25)

    x = torch.randn(shape, device=dev, dtype=torch.bfloat16)
    x[0, :, ..., 0] = -0.0

    with torch.no_grad():
        monkeypatch.setenv("REMI_MPS_WAN_RMS_NORM", "0")
        y_fallback = mod(x)
        y_ref = F.normalize(x, dim=1) * mod.scale * mod.gamma.to(x)
        monkeypatch.setenv("REMI_MPS_WAN_RMS_NORM", "1")
        y_fast = mod(x)

    assert torch.equal(y_fast.view(torch.int16), y_fallback.view(torch.int16))
    assert torch.equal(y_fast.view(torch.int16), y_ref.view(torch.int16))


@MPS_ONLY
@pytest.mark.parametrize("shape", [(1, 16, 1, 8, 8), (1, 16, 5, 7)])
def test_wan_rms_norm_nan_propagation_and_unaligned_storage_offset(shape):
    dev = torch.device("mps")
    torch.manual_seed(7)
    # Offset by 1 element so storage_offset % 4 != 0 even when S % 4 == 0.
    total = 1
    for d in shape:
        total *= d
    raw = torch.randn(total + 1, device=dev, dtype=torch.bfloat16)
    x = raw[1:].view(shape)
    assert x.is_contiguous() and x.storage_offset() == 1
    x[0, 0, ..., 0] = float("nan")
    gamma_big = torch.randn((shape[1] * 2,) + (1,) * (len(shape) - 2), device=dev, dtype=torch.bfloat16)
    gamma = gamma_big[shape[1] :]
    scale = shape[1] ** 0.5
    with torch.no_grad():
        y_ref = F.normalize(x, dim=1) * scale * gamma
        y_fast = _mps_kernels.mps_wan_rms_norm_bf16(x, gamma, scale)
    assert y_fast is not None
    assert torch.equal(torch.isnan(y_fast), torch.isnan(y_ref))
    assert torch.isnan(y_fast[0, :, ..., 0]).all()
    finite = ~torch.isnan(y_ref)
    assert torch.equal(y_fast[finite].view(torch.int16), y_ref[finite].view(torch.int16))


@MPS_ONLY
def test_wan_rms_norm_guards_and_fallback(monkeypatch):
    dev = torch.device("mps")
    mod = RMS_norm(32, channel_first=True, images=True, bias=False).to(dev, dtype=torch.bfloat16)
    x = torch.randn(1, 32, 8, 8, device=dev, dtype=torch.bfloat16)

    monkeypatch.setenv("REMI_MPS_WAN_RMS_NORM", "0")
    assert _mps_kernels.mps_wan_rms_norm_bf16(x, mod.gamma, mod.scale) is None
    monkeypatch.delenv("REMI_MPS_WAN_RMS_NORM", raising=False)

    with torch.enable_grad():
        assert _mps_kernels.mps_wan_rms_norm_bf16(x, mod.gamma, mod.scale) is None

    assert _mps_kernels.mps_wan_rms_norm_bf16(x.float(), mod.gamma, mod.scale) is None
    assert _mps_kernels.mps_wan_rms_norm_bf16(x.cpu(), mod.gamma.cpu(), mod.scale) is None
    assert _mps_kernels.mps_wan_rms_norm_bf16(x, mod.gamma.unsqueeze(-1), mod.scale) is None

    monkeypatch.setattr(_mps_kernels, "_LIB_CACHE", {})
    monkeypatch.setattr(torch.mps, "compile_shader", lambda _src: (_ for _ in ()).throw(RuntimeError("boom")))
    with torch.no_grad():
        assert _mps_kernels.mps_wan_rms_norm_bf16(x, mod.gamma, mod.scale) is None
        assert _mps_kernels._LIB_CACHE["wan_rms"] is None
        y = mod(x)
        assert y.shape == x.shape and torch.isfinite(y).all()
