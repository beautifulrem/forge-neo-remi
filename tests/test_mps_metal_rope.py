"""Regression tests for bitwise-exact MPS Metal RMSNorm + split-half RoPE kernels."""

from __future__ import annotations

import pytest
import torch

from backend.nn import _mps_kernels
from backend.quant_ops import ck

MPS_ONLY = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")


@MPS_ONLY
@pytest.mark.parametrize(
    "B,S,H,D,fb,fh",
    [
        (1, 2304, 16, 128, 1, 1),  # 768x768 (fused B=1 D=128 path)
        (1, 2240, 16, 128, 1, 1),  # 896x640 (fused B=1 D=128 path)
        (1, 77, 16, 128, 1, 1),  # unaligned token length
        (2, 128, 16, 128, 1, 1),  # CFG>1 broadcast freqs batch
        (2, 64, 8, 64, 2, 8),  # full non-broadcast freqs + smaller D
        (1, 33, 4, 192, 1, 4),  # non-power-of-two head_dim
    ],
)
def test_mps_metal_rope_bitwise_exact_and_non_aliasing(B, S, H, D, fb, fh):
    dev = torch.device("mps")
    torch.manual_seed(B * 1000 + S + D)
    q = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
    q_snap = q.clone()
    k_snap = k.clone()
    qs = torch.randn(D, device=dev, dtype=torch.bfloat16)
    ks = torch.randn(D, device=dev, dtype=torch.bfloat16)
    freqs = torch.randn(fb, S, fh, D // 2, 2, 2, device=dev, dtype=torch.float32)

    q_ref, k_ref = ck.rms_rope_split_half(q, k, freqs, qs, ks, 1e-6)
    res = _mps_kernels.mps_rms_rope_split_half(q, k, freqs, qs, ks, 1e-6)
    assert res is not None
    q_fast, k_fast = res

    assert torch.equal(q_fast.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(k_fast.contiguous().view(torch.int16), k_ref.contiguous().view(torch.int16))
    assert torch.equal(q.view(torch.int16), q_snap.view(torch.int16))
    assert torch.equal(k.view(torch.int16), k_snap.view(torch.int16))
    assert q_fast.data_ptr() != q.data_ptr()
    assert k_fast.data_ptr() != k.data_ptr()


@MPS_ONLY
def test_non_contiguous_special_values_and_k_scale_none():
    dev = torch.device("mps")
    torch.manual_seed(42)
    q_base = torch.randn(1, 16, 40, 128, device=dev, dtype=torch.bfloat16)
    k_base = torch.randn(1, 16, 40, 128, device=dev, dtype=torch.bfloat16)
    q = q_base.transpose(1, 2)
    k = k_base.transpose(1, 2)
    freqs = torch.randn(1, 40, 1, 64, 2, 2, device=dev, dtype=torch.float32).transpose(0, 2).transpose(0, 2)
    qs = torch.randn(128, device=dev, dtype=torch.bfloat16)

    q_ref, k_ref = ck.rms_rope_split_half(q, k, freqs, qs, None, 1e-6)
    res = _mps_kernels.mps_rms_rope_split_half(q, k, freqs, qs, None, 1e-6)
    assert res is not None
    assert torch.equal(res[0].view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(res[1].contiguous().view(torch.int16), k_ref.contiguous().view(torch.int16))

    q_sp = torch.zeros(1, 4, 2, 16, device=dev, dtype=torch.bfloat16)
    q_sp[0, 0, 0, 0] = -0.0
    q_sp[0, 1, 0, 0] = float("inf")
    q_sp[0, 2, 0, 0] = float("-inf")
    q_sp[0, 3, 0, 0] = float("nan")
    k_sp = q_sp.clone()
    qs_sp = torch.ones(16, device=dev, dtype=torch.bfloat16)
    fr_sp = torch.zeros(1, 4, 1, 8, 2, 2, device=dev, dtype=torch.float32)
    fr_sp[..., 0, 0] = 1.0
    fr_sp[..., 1, 1] = 1.0
    fr_sp[0, 0, 0, 1, 0, 0] = 1e38
    q_sp[0, 0, 0, 1] = 1e30

    q_ref2, k_ref2 = ck.rms_rope_split_half(q_sp, k_sp, fr_sp, qs_sp, qs_sp, 1e-6)
    res2 = _mps_kernels.mps_rms_rope_split_half(q_sp, k_sp, fr_sp, qs_sp, qs_sp, 1e-6)
    assert res2 is not None
    for a, b in ((res2[0], q_ref2), (res2[1], k_ref2)):
        nan_a, nan_b = torch.isnan(a), torch.isnan(b)
        assert torch.equal(nan_a, nan_b)
        mask = ~nan_a
        assert torch.equal(a.view(torch.int16)[mask], b.view(torch.int16)[mask])


@MPS_ONLY
def test_guards_kill_switch_and_compile_failure_fallback(monkeypatch):
    dev = torch.device("mps")
    q = torch.randn(1, 16, 4, 64, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 64, device=dev, dtype=torch.bfloat16)
    qs = torch.ones(64, device=dev, dtype=torch.bfloat16)
    freqs = torch.randn(1, 16, 1, 32, 2, 2, device=dev, dtype=torch.float32)

    monkeypatch.setenv("REMI_MPS_METAL_ROPE", "0")
    assert _mps_kernels.mps_rms_rope_split_half(q, k, freqs, qs, qs, 1e-6) is None
    monkeypatch.delenv("REMI_MPS_METAL_ROPE", raising=False)

    assert _mps_kernels.mps_rms_rope_split_half(q.float(), k.float(), freqs, qs.float(), qs.float(), 1e-6) is None
    assert _mps_kernels.mps_rms_rope_split_half(q, k, freqs, qs, qs, 1e-6, rot_dim=32) is None
    with torch.enable_grad():
        assert _mps_kernels.mps_rms_rope_split_half(q.clone().requires_grad_(True), k, freqs, qs, qs, 1e-6) is None
        assert _mps_kernels.mps_rms_rope_split_half(q, k, freqs, torch.nn.Parameter(qs.clone()), qs, 1e-6) is None
    p_qs = torch.nn.Parameter(qs.clone())
    p_ks = torch.nn.Parameter(qs.clone())
    with torch.no_grad():
        res_p = _mps_kernels.mps_rms_rope_split_half(q, k, freqs, p_qs, p_ks, 1e-6)
        ref_p = ck.rms_rope_split_half(q, k, freqs, p_qs, p_ks, 1e-6)
        assert res_p is not None
        assert torch.equal(res_p[0].view(torch.int16), ref_p[0].view(torch.int16))
        assert torch.equal(res_p[1].view(torch.int16), ref_p[1].view(torch.int16))
    assert _mps_kernels.mps_rms_rope_split_half(q.cpu(), k.cpu(), freqs.cpu(), qs.cpu(), qs.cpu(), 1e-6) is None

    monkeypatch.setattr(_mps_kernels, "_LIB_CACHE", {})
    monkeypatch.setattr(torch.mps, "compile_shader", lambda _src: (_ for _ in ()).throw(RuntimeError("boom")))
    assert _mps_kernels.mps_rms_rope_split_half(q, k, freqs, qs, qs, 1e-6) is None
    assert _mps_kernels._LIB_CACHE["rope"] is None


@MPS_ONLY
def test_anima_block_hits_fast_path_and_is_bitwise_exact(monkeypatch):
    import torch.nn.functional as F

    from backend.nn.anima import Block
    from backend.operations import using_forge_operations

    dev = torch.device("mps")
    torch.manual_seed(7)
    with using_forge_operations(dtype=torch.bfloat16, manual_cast_enabled=False):
        blk = Block(x_dim=128, context_dim=64, num_heads=4, mlp_ratio=2.0, adaln_lora_dim=32).to(dev, dtype=torch.bfloat16).eval()

    x = torch.randn(1, 1, 4, 4, 128, device=dev, dtype=torch.bfloat16)
    emb = torch.randn(1, 1, 128, device=dev, dtype=torch.bfloat16)
    adaln = torch.randn(1, 1, 384, device=dev, dtype=torch.bfloat16)
    ctx = torch.randn(1, 12, 64, device=dev, dtype=torch.bfloat16)
    rope = torch.randn(1, 16, 1, 16, 2, 2, device=dev, dtype=torch.float32)
    silu = F.silu(emb)

    hits = []
    orig = _mps_kernels.mps_rms_rope_split_half

    def _spy(*a, **kw):
        r = orig(*a, **kw)
        hits.append(r is not None)
        return r

    monkeypatch.setattr(_mps_kernels, "mps_rms_rope_split_half", _spy)
    with torch.no_grad():
        monkeypatch.setenv("REMI_MPS_METAL_ROPE", "0")
        y_ref = blk(x, emb, ctx, rope_emb_L_1_1_D=rope, adaln_lora_B_T_3D=adaln, silu_emb_B_T_D=silu)
        monkeypatch.setenv("REMI_MPS_METAL_ROPE", "1")
        y_fast = blk(x, emb, ctx, rope_emb_L_1_1_D=rope, adaln_lora_B_T_3D=adaln, silu_emb_B_T_D=silu)

    assert hits == [False, True]
    assert torch.equal(y_fast.view(torch.int16), y_ref.view(torch.int16))


@MPS_ONLY
def test_fused_rms_rope_b1_d128_exact_and_unaligned_offset():
    dev = torch.device("mps")
    torch.manual_seed(29)
    q = torch.randn(1, 257, 16, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 257, 16, 128, device=dev, dtype=torch.bfloat16)
    qs_buf = torch.randn(130, device=dev, dtype=torch.bfloat16)
    ks_buf = torch.randn(130, device=dev, dtype=torch.bfloat16)
    qs = qs_buf[1:129]
    ks = ks_buf[1:129]
    assert qs.storage_offset() == 1
    freqs = torch.randn(1, 257, 1, 64, 2, 2, device=dev, dtype=torch.float32)

    q_orig = q.clone()
    k_orig = k.clone()
    with torch.no_grad():
        q_ref, k_ref = ck.rms_rope_split_half(q, k, freqs, qs, ks, 1e-6)
        res = _mps_kernels.mps_rms_rope_split_half(q, k, freqs, qs, ks, 1e-6)
    assert res is not None
    q_fast, k_fast = res
    assert torch.equal(q.view(torch.int16), q_orig.view(torch.int16))
    assert torch.equal(k.view(torch.int16), k_orig.view(torch.int16))
    assert torch.equal(q_fast.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(k_fast.contiguous().view(torch.int16), k_ref.contiguous().view(torch.int16))
    assert k_fast.movedim(-2, 1).transpose(-2, -1).is_contiguous()
