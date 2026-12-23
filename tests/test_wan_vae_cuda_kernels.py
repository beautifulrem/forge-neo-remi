"""Regression tests for CUDA Triton WanVAE Decoder3d RMS_norm (+ SiLU) and channels_last_3d path."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from backend.nn import _cuda_kernels, _wan_cache, wan_vae
from backend.nn.wan_vae import RMS_norm


def test_non_cuda_and_decoder_scope_guards(monkeypatch):
    x = torch.randn(1, 16, 1, 8, 8, dtype=torch.bfloat16)
    gamma = torch.ones(16, 1, 1, 1, dtype=torch.bfloat16)
    assert _cuda_kernels.is_wan_decoder_active() is False
    with _cuda_kernels.activate_wan_decoder_norm():
        assert _cuda_kernels.is_wan_decoder_active() is True
    assert _cuda_kernels.is_wan_decoder_active() is False
    assert wan_vae._use_cuda_wan_decoder_cl3d(x, None) is False

    # TLS state restores cleanly even on exception.
    with pytest.raises(RuntimeError), _cuda_kernels.activate_wan_decoder_norm():
        assert _cuda_kernels.is_wan_decoder_active() is True
        raise RuntimeError("boom")
    assert _cuda_kernels.is_wan_decoder_active() is False

    with torch.no_grad():
        assert _cuda_kernels.cuda_wan_rms_norm_bf16(x, gamma, 4.0) is None
        assert _cuda_kernels.cuda_wan_rms_norm_bf16(x, gamma, 4.0, apply_silu=True) is None
        monkeypatch.setenv("REMI_CUDA_WAN_RMS_NORM", "0")
        assert _cuda_kernels.cuda_wan_rms_norm_bf16(x, gamma, 4.0) is None

    norm = RMS_norm(16, images=False)
    assert _wan_cache._try_fused_rms_silu(norm, torch.nn.SiLU(), x) is None

    x_cl = x.to(memory_format=torch.channels_last_3d)
    e5 = _wan_cache._empty_like_format(x_cl, (1, 16, 1, 12, 8))
    assert e5.is_contiguous(memory_format=torch.channels_last_3d)


def test_rocm_builds_keep_the_reference_path(monkeypatch):
    monkeypatch.setattr(_cuda_kernels, "_WAN_RMS_KERNEL", object())
    monkeypatch.setattr(_cuda_kernels, "_WAN_RMS_NHWC_KERNEL", object())
    monkeypatch.setattr(torch.version, "hip", "7.0")
    assert _cuda_kernels._get_wan_rms_kernels() == (None, None)


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="NVIDIA CUDA required")
@pytest.mark.parametrize("shape", [(1, 96, 1, 192, 192), (1, 192, 1, 128, 192), (1, 384, 128, 128)])
def test_cuda_wan_rms_norm_and_silu_match_reference(shape, monkeypatch):
    pytest.importorskip("triton")
    dev = torch.device("cuda")
    torch.manual_seed(shape[1])
    c = shape[1]
    images = len(shape) == 4
    mod = RMS_norm(c, channel_first=True, images=images, bias=False).to(device=dev, dtype=torch.bfloat16)
    torch.nn.init.normal_(mod.gamma)
    x = torch.randn(shape, device=dev, dtype=torch.bfloat16)
    mem_fmt = torch.channels_last if images else torch.channels_last_3d
    x_cl = x.to(memory_format=mem_fmt)

    for ctx_mgr in (torch.no_grad, torch.inference_mode):
        with ctx_mgr(), _cuda_kernels.activate_wan_decoder_norm():
            monkeypatch.setenv("REMI_CUDA_WAN_RMS_NORM", "0")
            y_ref = mod(x)
            y_silu_ref = F.silu(y_ref)
            monkeypatch.setenv("REMI_CUDA_WAN_RMS_NORM", "1")
            y_fast = mod(x)
            y_silu_fast = _cuda_kernels.cuda_wan_rms_norm_bf16(x, mod.gamma, mod.scale, apply_silu=True)
            y_nhwc_fast = _cuda_kernels.cuda_wan_rms_norm_bf16(x_cl, mod.gamma, mod.scale, apply_silu=True)
        assert y_fast.shape == y_ref.shape and y_fast.dtype == y_ref.dtype
        assert y_silu_fast is not None and y_nhwc_fast is not None
        assert y_nhwc_fast.is_contiguous(memory_format=mem_fmt)
        assert torch.allclose(y_fast.float(), y_ref.float(), atol=6e-2, rtol=2e-2)
        assert torch.allclose(y_silu_fast.float(), y_silu_ref.float(), atol=6e-2, rtol=2e-2)
        assert (y_silu_fast.view(torch.int16) != y_silu_ref.view(torch.int16)).float().mean().item() < 1e-4
        assert torch.equal(y_nhwc_fast.contiguous(), y_silu_ref)

    z = torch.zeros((1, c, 1, 4, 4) if not images else (1, c, 4, 4), device=dev, dtype=torch.bfloat16)
    z[0, 0, ..., 0] = float("nan")
    with torch.no_grad(), _cuda_kernels.activate_wan_decoder_norm():
        monkeypatch.setenv("REMI_CUDA_WAN_RMS_NORM", "0")
        z_ref = mod(z)
        monkeypatch.setenv("REMI_CUDA_WAN_RMS_NORM", "1")
        z_fast = mod(z)
    assert torch.equal(torch.isnan(z_fast), torch.isnan(z_ref))
    fin = ~torch.isnan(z_ref)
    assert torch.allclose(z_fast[fin].float(), z_ref[fin].float(), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_decoder_cl3d_parity_and_encoder_exact(monkeypatch):
    dev = torch.device("cuda")
    torch.manual_seed(41)
    vae = wan_vae.WanVAE(base_dim=32, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=1).to(device=dev, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for p in vae.parameters():
            p.normal_(0.0, 0.02)
    img = torch.randn(1, 3, 1, 64, 64, device=dev, dtype=torch.bfloat16)
    with torch.inference_mode():
        monkeypatch.setenv("REMI_CUDA_WAN_CL3D", "0")
        monkeypatch.setenv("REMI_CUDA_WAN_RMS_NORM", "0")
        ref_z = vae.encode(img)
        ref_rec = vae.decode(ref_z)

        monkeypatch.setenv("REMI_CUDA_WAN_CL3D", "1")
        monkeypatch.setenv("REMI_CUDA_WAN_RMS_NORM", "1")
        got_z = vae.encode(img)
        got_rec = vae.decode(got_z)

    assert torch.equal(got_z, ref_z)
    assert got_rec.is_contiguous()
    torch.testing.assert_close(got_rec.float(), ref_rec.float(), rtol=2e-2, atol=2e-2)
