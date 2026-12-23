"""Tests for PR 3: NVIDIA CUDA Attention Suite (Sage / Comfy-Kitchen INT8
attention upgrades, zero-sync + Triton Sparse Attention for head_dim=64/128,
and 2D Spatial Log-Radial Attention across Anima, FLUX, Qwen-Image, MOSS,
Z-Image, and SDXL)."""

from __future__ import annotations

import sys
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
RADIAL_SCRIPT = RADIAL_ROOT / "scripts" / "forge_radial.py"


@pytest.fixture(scope="module")
def sparse_mod():
    from remi.testing import webui_state

    with webui_state():
        yield harness.load_script(SPARSE_SCRIPT, "pr3_sparse_under_test")


@pytest.fixture(scope="module")
def radial_mod():
    if str(RADIAL_ROOT) not in sys.path:
        sys.path.insert(0, str(RADIAL_ROOT))
    from remi.testing import webui_state

    with webui_state():
        yield harness.load_script(RADIAL_SCRIPT, "pr3_radial_under_test")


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

    assert tsa.mask_density_from_bool(m2) == pytest.approx(0.5)
    assert tsa.mask_density_from_bool(torch.empty(0, dtype=torch.bool)) == 1.0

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


# region 4. 2D Spatial Radial Attention across all 6 image architectures


def test_2d_spatial_radial_mask_properties_and_triton_backend(radial_mod):
    from lib_radial import attn_mask

    # 32x32 image grid (1024 tokens) + 128 text prefix tokens = 1152 tokens -> 18 blocks of 64
    mask = attn_mask.query_2d_spatial_radial_mask(32, 32, 1152, block_size=64, decay_factor=0.2, text_prefix=128, device="cpu")
    assert mask.shape == (18, 18) and mask.dtype == torch.bool
    # Text prefix blocks [0, 1] are 100% dense (full rows & cols)
    assert mask[:2, :].all() and mask[:, :2].all()
    # Image interior has genuine sparsity (< 1.0 density) while keeping diagonal
    density = float(mask.float().mean())
    assert 0.25 < density < 0.95
    assert mask[torch.arange(18), torch.arange(18)].all()

    # Higher decay_factor keeps more blocks than lower decay_factor
    mask_wide = attn_mask.query_2d_spatial_radial_mask(32, 32, 1152, block_size=64, decay_factor=0.8, text_prefix=128, device="cpu")
    assert float(mask_wide.float().mean()) >= density

    # 2D Spatial Tiled Radial plan (64x64 image + 64 text prefix + 32 suffix) has low density (< 0.45) and exact permutation roundtrip
    qh, qw, img_s, img_e, per_tile_kv, tiled_density = attn_mask.query_2d_tiled_radial_plan(64, 64, 4096 + 96, decay_factor=0.2, text_prefix=64, device="cpu")
    assert (qh, qw, img_s, img_e) == (16, 16, 64, 4160)
    assert len(per_tile_kv) == 16 and 0.15 < tiled_density < 0.45
    x_img = torch.randn(1, 2, 4096, 32)
    x_tiled = attn_mask._permute_image_2d_tiled(x_img, 64, 64, qh, qw)
    torch.testing.assert_close(attn_mask._permute_image_2d_tiled(x_tiled, 64, 64, qh, qw, inverse=True), x_img)

    # Full radial_2d_attention works on 2D tiled layout (with text prefix & suffix), image-only Q (Qwen21), and non-multiple-of-8 fallback
    q_rad = torch.randn(1, 2, 4096 + 96, 64)
    out_rad = attn_mask.radial_2d_attention(q_rad, q_rad.clone(), q_rad.clone(), 64, 64, decay_factor=0.2, text_prefix=64)
    assert out_rad.shape == q_rad.shape and torch.isfinite(out_rad).all()
    q_img_only = torch.randn(1, 2, 4096, 64)
    k_with_prefix = torch.randn(1, 2, 4096 + 64, 64)
    out_qwen21 = attn_mask.radial_2d_attention(q_img_only, k_with_prefix, k_with_prefix.clone(), 64, 64, decay_factor=0.2, text_prefix=64)
    assert out_qwen21.shape == q_img_only.shape and torch.isfinite(out_qwen21).all()
    q_odd = torch.randn(1, 2, 196, 64)  # 14x14 grid -> raster fallback
    out_odd = attn_mask.radial_2d_attention(q_odd, q_odd.clone(), q_odd.clone(), 14, 14, decay_factor=0.2)
    assert out_odd.shape == q_odd.shape and torch.isfinite(out_odd).all()

    # TritonRadialBackend executes cleanly on Wan video layout without spas_sage_attn
    q = torch.randn(192, 2, 64)
    vid_mask = attn_mask.query_log_mask(192, 3, (attn_mask.mask_grid(192),), "cpu", "radial", block_size=64, decay_factor=0.2, model_type="wan")
    out = attn_mask.TritonRadialBackend(q, q.clone(), q.clone(), vid_mask, block_size=64)
    assert out.shape == (192, 2, 64) and torch.isfinite(out).all()


@pytest.mark.parametrize(
    ("cls_name", "attrs", "input_shape", "tokens", "dim_head", "expected_prefix"),
    [
        ("Anima", {"patch_spatial": 2}, (1, 16, 1, 32, 32), 256, 128, 0),
        ("IntegratedFluxTransformer2DModel", {"patch_size": 2}, (1, 16, 32, 32), 256 + 64, 128, 64),
        ("QwenImageTransformer2DModel", {"patch_size": 2}, (1, 16, 1, 32, 32), 256 + 64, 128, 64),
        ("MOSSImage", {}, (1, 16, 16, 16), 256 + 64, 128, 0),
        ("NextDiT", {"patch_size": 2}, (1, 16, 32, 32), 256 + 64, 128, 64),
        ("IntegratedUNet2DConditionModel", {}, (1, 4, 64, 64), 1024, 64, 0),
    ],
)
def test_radial_attention_patches_all_six_image_architectures(radial_mod, monkeypatch, cls_name, attrs, input_shape, tokens, dim_head, expected_prefix):
    dummy_cls = type(cls_name, (), attrs)
    dummy_model = dummy_cls()

    class _FakeUnet:
        def __init__(self):
            self.model_options = {"transformer_options": {}}
            self.wrapper = None

        def clone(self):
            c = _FakeUnet()
            c.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
            return c

        def get_model_object(self, _name):
            return dummy_model

        def set_model_unet_function_wrapper(self, fn):
            self.wrapper = fn

    seen_radial: list[tuple] = []

    def spy_radial(qh, kh, vh, gh, gw, **kw):
        seen_radial.append((gh, gw, kw["text_prefix"], tuple(qh.shape)))
        return F.scaled_dot_product_attention(qh, kh, vh, scale=kw.get("scale"))

    monkeypatch.setattr(radial_mod, "radial_2d_attention", spy_radial)
    patched = radial_mod.PatchRadialAttn.patch_radial_attn(_FakeUnet(), dense_block=1, dense_timestep=1, last_dense_timestep=1, block_size=64, decay_factor=0.2, allow_compile=False)
    assert getattr(patched.wrapper, "__spectrum_cache_safe__", False) is True
    override = patched.model_options["transformer_options"]["optimized_attention_override"]
    sigmas = torch.linspace(1.0, 0.0, 6)

    def fake_model(inp, _t, **c):
        q = torch.randn(1, tokens, 2 * dim_head)
        # Block 0 (< dense_block=1) stays dense; Block 2 runs 2D Radial Attention
        out0 = attention.attention_pytorch(q, q.clone(), q.clone(), heads=2, transformer_options={"optimized_attention_override": override, "block_index": 0})
        out2 = attention.attention_pytorch(q, q.clone(), q.clone(), heads=2, transformer_options={"optimized_attention_override": override, "block_index": 2})
        return out0, out2

    # Step 0 (< dense_timestep=1): radial inactive
    patched.wrapper(fake_model, {"input": torch.zeros(input_shape), "timestep": sigmas[0:1], "c": {"transformer_options": {"sampling_sigmas": sigmas}}})
    assert seen_radial == []

    # Step 2 (in radial range): Block 2 triggers 2D Radial Attention with exact grid & text_prefix
    patched.wrapper(fake_model, {"input": torch.zeros(input_shape), "timestep": sigmas[2:3], "c": {"transformer_options": {"sampling_sigmas": sigmas}}})
    assert len(seen_radial) == 1
    assert seen_radial[0][2] == expected_prefix
    assert seen_radial[0][3] == (1, 2, tokens, dim_head)


def test_radial_grid_prefix_with_refs_padding_and_qwen21_image_query(radial_mod):
    # Explicit img_token_start excludes trailing reference or NextDiT pad tokens
    assert radial_mod._infer_image_grid("IntegratedFluxTransformer2DModel", 2, (1, 16, 32, 32), 64 + 256 + 256, 64 + 256 + 256, {"img_token_start": 64}) == (16, 16, 64)
    assert radial_mod._infer_image_grid("NextDiT", 2, (1, 16, 104, 152), 32 + 52 * 76 + 16, 32 + 52 * 76 + 16, {"img_token_start": 32}) == (52, 76, 32)
    # Without explicit img_token_start, NextDiT with non-multiple-of-32 image grid safely returns None
    assert radial_mod._infer_image_grid("NextDiT", 2, (1, 16, 104, 152), 32 + 52 * 76 + 16, 32 + 52 * 76 + 16, {}) is None
    # Flux3 is image-first -> 0 prefix
    assert radial_mod._infer_image_grid("Flux3", 2, (1, 16, 32, 32), 256 + 64, 256 + 64, {}) == (16, 16, 0)
    # QwenImage21 image segment has q_len=img_tokens and k_len=prefix+img_tokens
    assert radial_mod._infer_image_grid("QwenImage21Transformer2DModel", 1, (1, 16, 32, 32), 1024, 1024 + 64, {}) == (32, 32, 64)


def test_radial_skips_cross_attn_unindexed_blocks_and_clears_caches(radial_mod, monkeypatch):
    from lib_radial import attn_mask

    dummy_model = type("Anima", (), {"patch_spatial": 2})()

    class _FakeUnet:
        def __init__(self):
            self.model_options = {"transformer_options": {}}
            self.wrapper = None

        def clone(self):
            c = _FakeUnet()
            c.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
            return c

        def get_model_object(self, _name):
            return dummy_model

        def set_model_unet_function_wrapper(self, fn):
            self.wrapper = fn

    seen: list[int] = []
    monkeypatch.setattr(radial_mod, "radial_2d_attention", lambda qh, kh, vh, gh, gw, **kw: (seen.append(1), F.scaled_dot_product_attention(qh, kh, vh))[1])
    patched = radial_mod.PatchRadialAttn.patch_radial_attn(_FakeUnet(), dense_block=1, dense_timestep=0, last_dense_timestep=0, block_size=64, decay_factor=0.2, allow_compile=False)
    override = patched.model_options["transformer_options"]["optimized_attention_override"]
    sigmas = torch.linspace(1.0, 0.0, 4)

    def fake_model(_inp, _t, **_c):
        q = torch.randn(1, 512, 2 * 128)
        # 1) Cross-attention with equal q/k/v length (e.g. 512-token Anima prompt & 512-token grid) MUST stay dense
        attention.attention_pytorch(q, q.clone(), q.clone(), heads=2, transformer_options={"optimized_attention_override": override, "block_index": 2, "is_cross_attn": True})
        # 2) Unindexed refinement block (no block_index while dense_block=1) MUST stay dense
        attention.attention_pytorch(q, q.clone(), q.clone(), heads=2, transformer_options={"optimized_attention_override": override})
        # 3) Indexed self-attention block (>= dense_block) runs radial
        attention.attention_pytorch(q, q.clone(), q.clone(), heads=2, transformer_options={"optimized_attention_override": override, "block_index": 2})

    patched.wrapper(fake_model, {"input": torch.zeros(1, 16, 1, 32, 64), "timestep": sigmas[1:2], "c": {"transformer_options": {"sampling_sigmas": sigmas}}})
    assert len(seen) == 1

    # clear_radial_caches reclaims all cached radial plans/masks cleanly
    attn_mask.query_2d_tiled_radial_plan(64, 64, 4096, decay_factor=0.2, text_prefix=0, device="cpu")
    assert attn_mask.query_2d_tiled_radial_plan.cache_info().currsize > 0
    attn_mask.clear_radial_caches()
    assert attn_mask.query_2d_tiled_radial_plan.cache_info().currsize == 0
