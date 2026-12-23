"""Regression tests for resident unpatched fast path in ForgeOperations."""

from __future__ import annotations

import torch

from backend import operations
from backend.operations import ForgeOperations as ops


def test_resident_fastpath_skips_manual_cast_and_matches_bitwise(monkeypatch):
    calls = []
    orig_wmc = operations.weights_manual_cast

    def spy_wmc(*args, **kwargs):
        calls.append(args[0])
        return orig_wmc(*args, **kwargs)

    monkeypatch.setattr(operations, "weights_manual_cast", spy_wmc)

    torch.manual_seed(0)
    lin = ops.Linear(16, 8, bias=True).to(torch.bfloat16)
    torch.nn.init.normal_(lin.weight, std=0.1)
    torch.nn.init.normal_(lin.bias, std=0.1)
    lin.parameters_manual_cast = True

    ln = ops.LayerNorm(16, elementwise_affine=False, eps=1e-6)
    ln.parameters_manual_cast = True

    rn = ops.RMSNorm(16, eps=1e-6).to(torch.bfloat16)
    torch.nn.init.normal_(rn.weight, mean=1.0, std=0.1)
    rn.parameters_manual_cast = True

    rn_add = ops.RMSNorm(16, add=True, eps=1e-6).to(torch.bfloat16)
    torch.nn.init.normal_(rn_add.weight, mean=0.0, std=0.1)
    rn_add.parameters_manual_cast = True

    x = torch.randn(4, 16, dtype=torch.bfloat16)

    monkeypatch.setenv("REMI_OPS_FAST_RESIDENT", "0")
    ref_lin = lin(x)
    ref_ln = ln(x)
    ref_rn = rn(x)
    ref_rn_add = rn_add(x)
    assert len(calls) == 4

    calls.clear()
    monkeypatch.setenv("REMI_OPS_FAST_RESIDENT", "1")
    fast_lin = lin(x)
    fast_ln = ln(x)
    fast_rn = rn(x)
    fast_rn_add = rn_add(x)
    assert calls == []
    assert torch.equal(fast_lin, ref_lin)
    assert torch.equal(fast_ln, ref_ln)
    assert torch.equal(fast_rn, ref_rn)
    assert torch.equal(fast_rn_add, ref_rn_add)

    # Fallback when weight_function (e.g. LoRA) is attached
    lin.weight_function = [lambda w: w * 2.0]
    out_patched = lin(x)
    assert len(calls) == 1
    assert torch.equal(out_patched, torch.nn.functional.linear(x, lin.weight * 2.0, lin.bias))
    lin.weight_function = []

    # Fallback when dtype differs
    calls.clear()
    out_fp32 = lin(x.float())
    assert len(calls) == 1
    assert out_fp32.dtype == torch.float32


def test_second_model_real_module_shapes_and_guard_fallbacks(monkeypatch):
    """Verify bitwise-exact parity across SDXL UNet, FLUX/Qwen/MOSS DiT, and WanVAE Conv3d shapes."""
    calls = []
    orig_wmc = operations.weights_manual_cast

    def spy_wmc(*args, **kwargs):
        calls.append(args[0])
        return orig_wmc(*args, **kwargs)

    monkeypatch.setattr(operations, "weights_manual_cast", spy_wmc)
    torch.manual_seed(14)

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dt = torch.bfloat16 if dev.type in ("cuda", "mps") else torch.float32

    sdxl_conv = ops.Conv2d(320, 320, kernel_size=3, padding=1, bias=True).to(device=dev, dtype=dt)
    sdxl_proj = ops.Linear(640, 1280, bias=True).to(device=dev, dtype=dt)
    flux_qkv = ops.Linear(512, 1536, bias=False).to(device=dev, dtype=dt)
    moss_ln = ops.LayerNorm(512, elementwise_affine=True, eps=1e-6).to(device=dev, dtype=dt)
    qwen_rms = ops.RMSNorm(128, add=True, eps=1e-6).to(device=dev, dtype=dt)
    wan_conv3d = ops.Conv3d(96, 96, kernel_size=(3, 3, 3), padding=(0, 1, 1), bias=True).to(device=dev, dtype=dt)

    for layer in (sdxl_conv, sdxl_proj, flux_qkv, moss_ln, qwen_rms, wan_conv3d):
        layer.parameters_manual_cast = True
        with torch.no_grad():
            for p in layer.parameters():
                p.normal_(0.0, 0.05)

    x_img = torch.randn(1, 320, 8, 8, device=dev, dtype=dt)
    x_sdxl = torch.randn(1, 16, 640, device=dev, dtype=dt)
    x_dit = torch.randn(1, 32, 512, device=dev, dtype=dt)
    x_head = torch.randn(1, 8, 16, 128, device=dev, dtype=dt)
    x_3d = torch.randn(1, 96, 1, 8, 8, device=dev, dtype=dt)

    with torch.no_grad():
        monkeypatch.setenv("REMI_OPS_FAST_RESIDENT", "0")
        refs = (
            sdxl_conv(x_img),
            sdxl_proj(x_sdxl),
            flux_qkv(x_dit),
            moss_ln(x_dit),
            qwen_rms(x_head),
            wan_conv3d(x_3d, autopad="causal_zero"),
        )
        assert len(calls) == 6

        calls.clear()
        monkeypatch.setenv("REMI_OPS_FAST_RESIDENT", "1")
        fasts = (
            sdxl_conv(x_img),
            sdxl_proj(x_sdxl),
            flux_qkv(x_dit),
            moss_ln(x_dit),
            qwen_rms(x_head),
            wan_conv3d(x_3d, autopad="causal_zero"),
        )
        assert calls == []
        for f, r in zip(fasts, refs, strict=True):
            assert torch.equal(f, r)

        # Bias patch (bias_function) must fall back to weights_manual_cast
        sdxl_proj.bias_function = [lambda b: b + 0.5]
        out_bias_patch = sdxl_proj(x_sdxl)
        assert len(calls) == 1
        assert torch.equal(out_bias_patch, torch.nn.functional.linear(x_sdxl, sdxl_proj.weight, sdxl_proj.bias + 0.5))
        sdxl_proj.bias_function = []

        # CPU fallback path must remain bitwise exact
        cpu_lin = ops.Linear(32, 64, bias=True).to(dtype=torch.float32)
        torch.nn.init.normal_(cpu_lin.weight, std=0.05)
        torch.nn.init.normal_(cpu_lin.bias, std=0.05)
        cpu_lin.parameters_manual_cast = True
        x_cpu = torch.randn(2, 32, dtype=torch.float32)
        monkeypatch.setenv("REMI_OPS_FAST_RESIDENT", "0")
        ref_cpu = cpu_lin(x_cpu)
        monkeypatch.setenv("REMI_OPS_FAST_RESIDENT", "1")
        fast_cpu = cpu_lin(x_cpu)
        assert torch.equal(fast_cpu, ref_cpu)
