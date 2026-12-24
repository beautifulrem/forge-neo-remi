"""Tests for PR 3: NVIDIA CUDA Attention Suite (Sage / Comfy-Kitchen INT8
attention upgrades, zero-sync + Triton Sparse Attention for head_dim=64/128,
and Wan's Radial Attention without the SpargeAttn kernel)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import remi_port_harness as harness
import torch
import torch.nn.functional as F

from backend import attention
from backend.nn import _triton_sparse_attn as tsa

REPO = Path(__file__).resolve().parents[1]
SPARSE_SCRIPT = REPO / "extensions-builtin" / "sd_forge_sparse" / "scripts" / "sparse.py"
RADIAL_ROOT = REPO / "extensions-builtin" / "sd_forge_radial"


@pytest.fixture(scope="module")
def sparse_mod():
    from remi.testing import webui_state

    with webui_state():
        yield harness.load_script(SPARSE_SCRIPT, "pr3_sparse_under_test")


# region 1. _triton_sparse_attn utilities & reference exactness


def test_triton_sparse_csr_dynamic_mask_and_reference_attention(monkeypatch):
    monkeypatch.delenv("REMI_TRITON_SPARSE_ATTN", raising=False)
    assert tsa.triton_sparse_enabled() is True
    assert tsa.cuda_sparse_available(torch.device("cpu")) is False
    assert tsa.triton_sparse_available(torch.device("cpu")) is False
    monkeypatch.setenv("REMI_TRITON_SPARSE_ATTN", "0")
    assert tsa.triton_sparse_enabled() is False
    assert tsa.cuda_sparse_available() is False
    assert tsa.triton_sparse_available() is False
    monkeypatch.delenv("REMI_TRITON_SPARSE_ATTN")
    # Mocked CUDA SM 7.5 vs SM 8.0 capability gating
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
    ):
        assert tsa.cuda_sparse_available() is True
        assert tsa.cuda_sparse_available(torch.device("cuda")) is True
        assert tsa.triton_sparse_available(torch.device("cuda")) is False
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
        patch.object(tsa, "_TRITON_AVAILABLE", True),
    ):
        assert tsa.triton_sparse_available(torch.device("cuda")) is True

    # CSR conversion on 2D, 3D, 4D masks + validation
    m2 = torch.tensor([[True, False, True], [False, True, False]])
    idx2, cnt2 = tsa.block_mask_to_csr(m2)
    assert cnt2.tolist() == [[2, 1]]
    assert idx2[0, 0, :2].tolist() == [0, 2]
    assert idx2[0, 1, :1].tolist() == [1]

    idx3, cnt3 = tsa.block_mask_to_csr(m2.unsqueeze(0))
    assert torch.equal(idx3, idx2) and torch.equal(cnt3, cnt2)
    idx4, cnt4 = tsa.block_mask_to_csr(m2.unsqueeze(0).unsqueeze(0))
    assert torch.equal(idx4, idx2) and torch.equal(cnt4, cnt2)
    with pytest.raises(ValueError, match="2D, 3D, or 4D"):
        tsa.block_mask_to_csr(torch.ones(4, dtype=torch.bool))


    # Dynamic sparse routing on ragged sequence (200 tokens, block_size=64 -> 4 blocks)
    torch.manual_seed(0)
    q = torch.randn(1, 2, 200, 64)
    k = torch.randn(1, 2, 200, 64)
    v = torch.randn(1, 2, 200, 64)
    dyn_mask = tsa.compute_dynamic_sparse_mask(q, k, tau=1.3, block_size=64, sink_blocks=1, extra_tokens=128)
    assert dyn_mask.shape == (1, 2, 4, 4)
    # Sink block 0 and diagonal band |i-j|<=1 always active
    assert dyn_mask[..., 0].all() and dyn_mask[:, :, 0, :].all()
    assert dyn_mask[:, :, torch.arange(4), torch.arange(4)].all()

    # All-True block mask reproduces exact dense SDPA (both direct and memory-bounded chunked paths)
    full_mask = torch.ones((4, 4), dtype=torch.bool)
    out_full = tsa.block_sparse_attention(q, k, v, full_mask, block_size=64)
    torch.testing.assert_close(out_full, F.scaled_dot_product_attention(q, k, v), rtol=1e-5, atol=1e-5)

    # Bounded-memory chunked reference paths (broadcast 2D & per-head 4D) match exact dense mask SDPA
    sparse_2d = torch.tensor([[True, False, True, False], [True, True, False, False], [False, True, True, False], [False, False, False, False]])
    ref_2d = tsa.reference_block_sparse_attention(q, k, v, sparse_2d, block_size=64)
    ref_4d = tsa.reference_block_sparse_attention(q, k, v, dyn_mask, block_size=64)
    with patch.object(tsa, "_MAX_DENSE_MASK_ELEMENTS", 64):
        chunk_2d = tsa.reference_block_sparse_attention(q, k, v, sparse_2d, block_size=64)
        chunk_4d = tsa.reference_block_sparse_attention(q, k, v, dyn_mask, block_size=64)
    torch.testing.assert_close(chunk_2d[:, :, :192, :], ref_2d[:, :, :192, :], rtol=1e-5, atol=1e-5)
    assert (chunk_2d[:, :, 192:, :] == 0).all()
    torch.testing.assert_close(chunk_4d, ref_4d, rtol=1e-5, atol=1e-5)

    # Dynamic sparse attention wrapper runs cleanly on CPU fallback for head_dim=64 and 128
    out_dyn = tsa.triton_dynamic_sparse_attention(q, k, v, tau=1.3, extra_tokens=64, sink_blocks=1)
    assert out_dyn.shape == q.shape and torch.isfinite(out_dyn).all()
    out_3d = tsa.reference_block_sparse_attention(q, k, v, dyn_mask.reshape(2, 4, 4), block_size=64)
    assert out_3d.shape == q.shape

    # Super-Tile Tensor Core Dynamic Sparse Attention: short dense bypass, high-density bypass, sparse & ragged tail
    out_short = tsa.supertile_dynamic_sparse_attention(q, k, v, tau=1.3)
    torch.testing.assert_close(out_short, F.scaled_dot_product_attention(q, k, v), rtol=1e-5, atol=1e-5)

    q_long = torch.randn(1, 2, 1050, 64)  # ragged (> 512, not divisible by 64 or 256)
    k_long = torch.randn(1, 2, 1050, 64)
    v_long = torch.randn(1, 2, 1050, 64)
    # High tau triggers genuine sparse super-tile gather + ragged valid_mask
    out_st = tsa.supertile_dynamic_sparse_attention(q_long, k_long, v_long, tau=3.0, sink_blocks=1, extra_tokens=64)
    assert out_st.shape == q_long.shape and torch.isfinite(out_st).all()
    # Negative tau selects all blocks -> hits >= 0.72 density dense bypass exactly
    out_dense_bypass = tsa.supertile_dynamic_sparse_attention(q_long, k_long, v_long, tau=-10.0)
    torch.testing.assert_close(out_dense_bypass, F.scaled_dot_product_attention(q_long, k_long, v_long), rtol=1e-5, atol=1e-5)


def test_parse_dense_block_spec_and_sensitive_block_matching():
    assert tsa.parse_dense_block_spec("") == (frozenset(), False)
    assert tsa.parse_dense_block_spec("first, 2-4, 9, last, , bad") == (frozenset({0, 2, 3, 4, 9}), True)
    assert tsa.is_sensitive_dense_block({"block_index": 0, "total_blocks": 10}, "0,last") is True
    assert tsa.is_sensitive_dense_block({"block_index": 9, "total_blocks": 10}, "0,last") is True
    assert tsa.is_sensitive_dense_block({"block_index": 5, "total_blocks": 10}, "0,last") is False
    assert tsa.is_sensitive_dense_block({}, "0,last") is False
    assert tsa.is_sensitive_dense_block({"block_index": 0}, "") is False


# endregion


# region 2. attention_comfy_kitchen_int8 & attention_sage upgrades


def test_ck_int8_attention_fallback_and_sensitive_blocks(monkeypatch):
    q = torch.randn(1, 32, 128)
    k = torch.randn(1, 32, 128)
    v = torch.randn(1, 32, 128)
    ref = attention.attention_pytorch(q, k, v, heads=2)

    # On CPU, attention_comfy_kitchen_int8 cleanly falls back to attention_pytorch
    torch.testing.assert_close(attention.attention_comfy_kitchen_int8(q, k, v, heads=2), ref)

    # Mocked CUDA eligibility exercises direct ck.int8_attention & runtime error fallback
    calls: list[str] = []

    def fake_int8(qh, kh, vh, scale=None, attn_mask=None):
        calls.append("int8")
        return F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask, scale=scale)

    with (
        patch.object(attention, "_ck_int8_eligible", return_value=True),
        patch.object(attention.ck, "int8_attention", side_effect=fake_int8),
    ):
        out_ok = attention.attention_comfy_kitchen_int8(q, k, v, heads=2)
        torch.testing.assert_close(out_ok, ref)
    assert calls == ["int8"]

    # Runtime exception inside ck.int8_attention cleanly falls back to exact PyTorch SDPA
    with (
        patch.object(attention, "_ck_int8_eligible", return_value=True),
        patch.object(attention.ck, "int8_attention", side_effect=RuntimeError("unsupported mask")),
    ):
        out_fb = attention.attention_comfy_kitchen_int8(q, k, v, heads=2)
        torch.testing.assert_close(out_fb, ref)

    # Sensitive dense block env forces exact PyTorch attention even on eligible CUDA
    monkeypatch.setenv("REMI_INT8_ATTN_DENSE_BLOCKS", "0,last")
    assert attention._ck_int8_eligible(q.half(), k.half(), v.half(), 64, {"block_index": 0, "total_blocks": 12}) is False
    assert attention._ck_int8_eligible(q.half(), k.half(), v.half(), 64, {"block_index": 11, "total_blocks": 12}) is False
    # FP32 stays ineligible so --force-upcast-attention preserves exact FP32
    assert attention._ck_int8_eligible(q, k, v, 64, None) is False
    monkeypatch.delenv("REMI_INT8_ATTN_DENSE_BLOCKS")


def test_sage_attention_forwards_scale_gqa_and_prechecks_masks(monkeypatch):
    seen: list[dict] = []

    def fake_sage(q, k, v, **kw):
        seen.append({"q_shape": tuple(q.shape), "k_shape": tuple(k.shape), "dtype": q.dtype, **kw})
        if kw["tensor_layout"] == "NHD":
            qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
            return F.scaled_dot_product_attention(qh, kh, vh, scale=kw.get("sm_scale")).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, scale=kw.get("sm_scale"))

    monkeypatch.setattr(attention, "IS_SAGE_1", False, raising=False)
    monkeypatch.setattr(attention, "IS_SAGE_3", False, raising=False)
    monkeypatch.setattr(attention, "sageattn", fake_sage, raising=False)

    q = torch.randn(1, 16, 4 * 64)
    k = torch.randn(1, 16, 2 * 64)  # GQA: 2 KV heads vs 4 Q heads
    v = torch.randn(1, 16, 2 * 64)
    ref = attention.attention_pytorch(q, k, v, heads=4, enable_gqa=True, scale=0.1)

    with patch.object(attention, "_sage_precheck_fallback", return_value=False):
        out = attention.attention_sage(q, k, v, heads=4, enable_gqa=True, scale=0.1)
    assert len(seen) == 1
    assert seen[0]["sm_scale"] == 0.1
    assert seen[0]["k_shape"] == seen[0]["q_shape"]  # GQA KV heads expanded cleanly
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    # Unsupported bool mask triggers clean pre-check fallback without calling sageattn or spamming logger.error
    # AND preserves original FP32 input dtype/precision without prior FP16/BF16 downcast
    seen.clear()
    bool_mask = torch.ones(1, 1, 16, 16, dtype=torch.bool)
    with patch.object(attention.logger, "error") as err_spy:
        out_masked = attention.attention_sage(q, k, v, heads=4, mask=bool_mask, enable_gqa=True)
    assert seen == [] and err_spy.call_count == 0
    assert out_masked.dtype == torch.float32 and out_masked.shape == q.shape
    ref_masked = attention.attention_pytorch(q, k, v, heads=4, mask=bool_mask, enable_gqa=True)
    torch.testing.assert_close(out_masked, ref_masked, atol=1e-5, rtol=1e-5)


# endregion


# region 3. Sparse Attention zero-sync sigma cache & Triton head_dim=64 (SDXL) dispatch


def test_sparse_sigma_cache_and_triton_head_dim_64_dispatch(sparse_mod, monkeypatch):
    patch_obj = sparse_mod.SparseAttnPatch(tau=1.3, sigma_start=0.8, sigma_end=0.1, min_tokens=0, extra_tokens=64, dense_blocks=set(), verbose=False, fused=True)
    sigmas = torch.tensor([0.5])
    # First call populates cache; repeated calls with same tensor version hit cache cleanly
    assert patch_obj.dense_reason({"sigmas": sigmas}, 1024, 0) is None
    assert patch_obj._sigma_val == pytest.approx(0.5)
    assert patch_obj.dense_reason({"sigmas": sigmas}, 1024, 0) is None
    # In-place sigma mutation invalidates cached value via tensor_version
    sigmas.fill_(0.95)
    assert patch_obj.dense_reason({"sigmas": sigmas}, 1024, 0) == 'sigma outside the "Timestep Range"'
    # Under torch.inference_mode() (tensor_version == -1), explicit model-call lifetime caches sigma per call
    with torch.inference_mode():
        inf_sigma = torch.tensor([0.5])
        patch_obj.begin_call()
        try:
            assert patch_obj.dense_reason({"sigmas": inf_sigma}, 1024, 0) is None
            assert patch_obj._call_sigma_val == pytest.approx(0.5)
            # Reused within same model call without re-reading
            assert patch_obj.dense_reason({"sigmas": inf_sigma}, 1024, 0) is None
        finally:
            patch_obj.end_call()
        assert patch_obj._call_sigma_val is None

    # On CUDA with head_dim=64 (SDXL) where ck.sol_attn rejects dim_head!=128, override dispatches to Triton sparse
    triton_calls: list[tuple] = []

    def fake_triton(qh, kh, vh, **kw):
        triton_calls.append((tuple(qh.shape), kw["tau"], kw["extra_tokens"]))
        return F.scaled_dot_product_attention(qh, kh, vh, scale=kw.get("scale"))

    monkeypatch.setattr(sparse_mod, "_can_use_triton_sparse", lambda qs, ks, vs, d: d == 64)
    monkeypatch.setattr(sparse_mod, "triton_dynamic_sparse_attention", fake_triton)
    override = sparse_mod.make_attention_override(patch_obj, None)
    q64 = torch.randn(1, 256, 2 * 64)
    sigmas.fill_(0.5)
    out = attention.attention_pytorch(q64, q64.clone(), q64.clone(), heads=2, transformer_options={"optimized_attention_override": override, "sigmas": sigmas})
    assert triton_calls == [((1, 2, 256, 64), 1.3, 64)]
    assert out.shape == q64.shape


# endregion


# region 4. Radial Attention on Wan without the SpargeAttn kernel


def test_radial_runs_the_wan_mask_without_the_kernel_package(monkeypatch):
    monkeypatch.syspath_prepend(str(RADIAL_ROOT))
    from lib_radial import attn_mask

    monkeypatch.setattr(attn_mask, "block_sparse_sage2_attn_cuda", None)
    tokens, q = 1536, torch.randn(1536, 2, 64)
    out = attn_mask.RadialAttention(q, q, q, mask_map=attn_mask.MaskMap(tokens, 6), block_size=128, decay_factor=0.2, model_type="wan")
    blocks = attn_mask.query_log_mask(tokens, 6, (tokens,), q.device, "radial", block_size=128, decay_factor=0.2, model_type="wan")
    assert not blocks.all()
    mask = blocks.repeat_interleave(128, 0).repeat_interleave(128, 1)
    hsd = q.transpose(0, 1)
    torch.testing.assert_close(out, F.scaled_dot_product_attention(hsd, hsd, hsd, attn_mask=mask).transpose(0, 1))
