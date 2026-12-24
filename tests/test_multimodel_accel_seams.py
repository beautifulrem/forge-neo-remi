"""Tests for multi-model full-precision acceleration seams, lossless cross-step
caching, attention override propagation, and CUDA fused operator dispatch across
FLUX, Qwen-Image, FLUX.3, MOSS-Image, Z-Image, and SDXL."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from backend import operations
from backend.args import dynamic_args
from backend.nn import _cuda_fusion
from backend.nn._cache import ContextSnapshotCache
from backend.nn.dit_registry import get_dit_capability, match_spectrum_capability
from backend.nn.flux import IntegratedFluxTransformer2DModel, timestep_embedding
from backend.nn.flux3 import Flux3
from backend.nn.lumina import NextDiT
from backend.nn.moss_image import MOSSImage, situ
from backend.nn.qwen import QwenImageTransformer2DModel
from backend.nn.unet import IntegratedUNet2DConditionModel


def _tiny_flux(*, guidance_embed: bool = True, global_modulation: bool = False) -> IntegratedFluxTransformer2DModel:
    torch.manual_seed(0)
    return IntegratedFluxTransformer2DModel(
        in_channels=4,
        out_channels=4,
        vec_in_dim=None if global_modulation else 16,
        context_in_dim=16,
        hidden_size=32,
        mlp_ratio=2.0,
        num_heads=2,
        depth=1,
        depth_single_blocks=1,
        axes_dim=[4, 6, 6],
        theta=10000,
        patch_size=2,
        qkv_bias=True,
        guidance_embed=guidance_embed,
        global_modulation=global_modulation,
    ).eval()


def _tiny_qwen() -> QwenImageTransformer2DModel:
    torch.manual_seed(1)
    return QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=16,
        out_channels=4,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=16,
        pooled_projection_dim=16,
        axes_dims_rope=(4, 6, 6),
    ).eval()


def _tiny_sdxl_unet() -> IntegratedUNet2DConditionModel:
    torch.manual_seed(2)
    return IntegratedUNet2DConditionModel(
        in_channels=4,
        model_channels=32,
        out_channels=4,
        num_res_blocks=1,
        channel_mult=(1, 2),
        use_spatial_transformer=True,
        transformer_depth=[0, 1],
        transformer_depth_middle=1,
        transformer_depth_output=[0, 0, 1, 1],
        context_dim=16,
        num_head_channels=16,
        use_linear_in_transformer=True,
        num_classes="sequential",
        adm_in_channels=16,
    ).eval()


# region 1. _cuda_fusion helpers & fallback / mocked CUDA dispatch


def test_cuda_fusion_env_guards_and_fallback_exactness(monkeypatch):
    _cuda_fusion.clear_fused_op_cache()
    x = torch.randn(2, 6, 16)
    scale = torch.randn(2, 1, 16)
    shift = torch.randn(2, 1, 16)
    gate = torch.randn(2, 1, 16)
    res = torch.randn(2, 6, 16)

    ln = nn.LayerNorm(16, elementwise_affine=False, eps=1e-6)
    torch.testing.assert_close(_cuda_fusion.fused_adaln(x, ln, scale, shift), torch.addcmul(shift, ln(x), 1 + scale))

    rms = nn.RMSNorm(16, eps=1e-6)
    torch.testing.assert_close(_cuda_fusion.fused_rms_adaln(x, rms, scale), rms(x) * (1 + scale))
    torch.testing.assert_close(_cuda_fusion.fused_rms_adaln(x, rms, scale, shift), torch.addcmul(shift, rms(x), 1 + scale))
    torch.testing.assert_close(_cuda_fusion.fused_rms_gated_residual(x, res, rms, gate), res + gate * rms(x))

    # Small BF16 RMS weights with zero scale must preserve the nonzero learned multiplier
    rms_small = nn.RMSNorm(16, eps=1e-6).to(torch.bfloat16)
    with torch.no_grad():
        rms_small.weight.fill_(0.001)
    x_bf16 = torch.randn(2, 6, 16, dtype=torch.bfloat16)
    zero_scale = torch.zeros(2, 1, 16, dtype=torch.bfloat16)
    out_small = _cuda_fusion.fused_rms_adaln(x_bf16, rms_small, zero_scale)
    torch.testing.assert_close(out_small, rms_small(x_bf16))
    assert out_small.abs().max() > 0

    y = torch.randn(2, 6, 32)
    h, g = y.chunk(2, dim=-1)
    torch.testing.assert_close(_cuda_fusion.fused_situ(y), situ(h, g))

    # Modulation shape prep covers per-token, per-batch, global, and unsupported shapes
    assert _cuda_fusion._prep_mod_2d(torch.randn(2, 6, 16), x)[1] == 1
    assert _cuda_fusion._prep_mod_2d(torch.randn(2, 1, 16), x)[1] == 6
    assert _cuda_fusion._prep_mod_2d(torch.randn(1, 1, 16), x)[1] == 12
    assert _cuda_fusion._prep_mod_2d(torch.randn(2, 6, 8), x) is None
    assert _cuda_fusion._prep_mod_2d(torch.randn(3, 2, 16), x) is None

    monkeypatch.delenv("REMI_CUDA_FUSED_OPS", raising=False)
    assert _cuda_fusion.fused_ops_enabled() is True
    assert _cuda_fusion.has_fused_ck_op("adaln", x) is False

    monkeypatch.setenv("REMI_CUDA_FUSED_OPS", "0")
    assert _cuda_fusion.fused_ops_enabled() is False
    assert _cuda_fusion.has_fused_ck_op("adaln", x) is False


def test_cuda_fusion_dispatches_to_ck_and_handles_plain_vs_forge_rms():
    _cuda_fusion.clear_fused_op_cache()
    x = torch.randn(2, 4, 16)
    scale = torch.randn(2, 1, 16)
    shift = torch.randn(2, 1, 16)
    gate = torch.randn(2, 1, 16)
    res = torch.randn(2, 4, 16)
    ln = nn.LayerNorm(16, elementwise_affine=False, eps=1e-6)
    rms_no_weight = nn.RMSNorm(16, eps=1e-6, elementwise_affine=False)
    plain_rms = nn.RMSNorm(16, eps=1e-6, elementwise_affine=True)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        forge_rms = nn.RMSNorm(16, eps=1e-6, elementwise_affine=True)
    calls: list[str] = []

    with (
        patch.object(_cuda_fusion, "has_fused_ck_op", return_value=True),
        patch.object(_cuda_fusion.ck, "adaln", side_effect=lambda a, s, sh, eps: calls.append("adaln") or torch.addcmul(sh, ln(a), 1 + s)),
        patch.object(_cuda_fusion.ck, "rms_adaln", side_effect=lambda a, s, sh, eps: calls.append("rms_adaln") or torch.addcmul(sh, torch.nn.functional.rms_norm(a, (16,), eps=eps), 1 + s)),
        patch.object(_cuda_fusion.ck, "rms_gated_residual", side_effect=lambda a, w, r, g, eps: calls.append("rms_gated_residual") or r + g * torch.nn.functional.rms_norm(a, (16,), w, eps)),
    ):
        out_adaln = _cuda_fusion.fused_adaln(x, ln, scale, shift)
        out_rms = _cuda_fusion.fused_rms_adaln(x, rms_no_weight, scale)
        # Ordinary nn.RMSNorm works without Forge weight_function/bias_function attributes
        out_plain = _cuda_fusion.fused_rms_gated_residual(x, res, plain_rms, gate)
        # Forge-wrapped RMSNorm uses weights_manual_cast cleanly
        out_forge = _cuda_fusion.fused_rms_gated_residual(x, res, forge_rms, gate)

    assert calls == ["adaln", "rms_adaln", "rms_gated_residual", "rms_gated_residual"]
    torch.testing.assert_close(out_adaln, torch.addcmul(shift, ln(x), 1 + scale))
    torch.testing.assert_close(out_rms, rms_no_weight(x) * (1 + scale))
    torch.testing.assert_close(out_plain, res + gate * plain_rms(x))
    torch.testing.assert_close(out_forge, res + gate * forge_rms(x))


def test_has_fused_ck_op_caches_cuda_registry_probe():
    _cuda_fusion.clear_fused_op_cache()
    fake_x = SimpleNamespace(device=torch.device("cuda", 0), dtype=torch.bfloat16)
    with patch.object(_cuda_fusion.ck.registry, "get_capable_backend", return_value="cuda") as probe:
        assert _cuda_fusion.has_fused_ck_op("adaln", fake_x) is True
        assert _cuda_fusion.has_fused_ck_op("adaln", fake_x) is True
        assert probe.call_count == 1
    _cuda_fusion.clear_fused_op_cache()
    with patch.object(_cuda_fusion.ck.registry, "get_capable_backend", side_effect=RuntimeError("no backend")):
        assert _cuda_fusion.has_fused_ck_op("adaln", fake_x) is False
    _cuda_fusion.clear_fused_op_cache()
    with patch.object(torch.compiler, "is_compiling", return_value=True):
        assert _cuda_fusion.has_fused_ck_op("adaln", fake_x) is False
    _cuda_fusion.clear_fused_op_cache()


# endregion


# region 2. ContextSnapshotCache


def test_context_snapshot_cache_identity_content_and_inference_mutation():
    cache = ContextSnapshotCache(max_entries=2)
    t1 = torch.randn(2, 4, 8)
    eid1, _ = cache.put(t1, ("k",), "v1")
    assert cache.lookup(t1, ("k",)) == (eid1, "v1")
    assert cache.lookup(t1.clone(), ("k",)) == (eid1, "v1")
    assert cache.lookup(t1, ("other",)) == (None, None)

    # Inference tensors have version == -1 and must verify content to catch in-place writes
    with torch.inference_mode():
        inf = torch.ones(2, 4, 8)
        eid_inf, _ = cache.put(inf, ("inf",), "v_inf")
        assert cache.lookup(inf, ("inf",)) == (eid_inf, "v_inf")
        inf.add_(1.0)
        assert cache.lookup(inf, ("inf",)) == (None, None)

    # LRU eviction at max_entries=2
    t2 = torch.randn(2, 4, 8)
    t3 = torch.randn(2, 4, 8)
    cache.put(t2, ("k",), "v2")
    cache.put(t3, ("k",), "v3")
    assert cache.lookup(t1, ("k",)) == (None, None)
    assert cache.lookup(t2, ("k",))[1] == "v2"
    cache.clear()
    assert cache.lookup(t2, ("k",)) == (None, None)


# endregion


# region 3. FLUX.1 / FLUX.2 pre-head seam, split-CFG replay & lossless caching


def test_flux_pre_head_seam_split_cfg_and_cross_step_caches(monkeypatch):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    dit = _tiny_flux(guidance_embed=True, global_modulation=False)
    cap = match_spectrum_capability(dit)
    assert cap is not None and cap.spectrum_capture_attr == "flux_final_input"

    x = torch.randn(1, 4, 8, 8)
    t = torch.tensor([0.8])
    ctx_c = torch.randn(1, 5, 16)
    ctx_u = torch.randn(1, 5, 16)
    y_c = torch.randn(1, 16)
    y_u = torch.randn(1, 16)
    g = torch.tensor([3.5])

    captured: list[torch.Tensor] = []
    handle = dit.flux_final_input.register_forward_pre_hook(lambda _m, a: captured.append(a[0].detach().clone()))
    try:
        with torch.inference_mode():
            out_c = dit(x, t, ctx_c, y=y_c, guidance=g)
            # Second step with cloned ctx_c & same spatial shape hits RoPE + text caches
            with patch.object(dit.pe_embedder, "forward", wraps=dit.pe_embedder.forward) as pe_spy, patch.object(dit.txt_in, "forward", wraps=dit.txt_in.forward) as txt_spy:
                out_c2 = dit(x, t, ctx_c.clone(), y=y_c, guidance=g)
                assert pe_spy.call_count == 0
                assert txt_spy.call_count == 0
            # Interleaved unconditional branch with distinct pooled y_u
            out_u = dit(x, t, ctx_u, y=y_u, guidance=g)
    finally:
        handle.remove()

    torch.testing.assert_close(out_c2, out_c)
    assert len(captured) == 3

    # Split-CFG replay: replaying cond feature AFTER uncond ran uses cond's own y_c & guidance
    predictor = SimpleNamespace(timestep=lambda s: s, calculate_denoised=lambda _s, out, _x: out)
    with torch.inference_mode():
        replayed_c = cap.spectrum_fast_forward(dit, predictor, t, x, captured[0], cond={"y": y_c, "guidance": g})
        replayed_u = cap.spectrum_fast_forward(dit, predictor, t, x, captured[2], cond={"y": y_u, "guidance": g})
        torch.testing.assert_close(replayed_c, out_c, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(replayed_u, out_u, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(replayed_c, replayed_u)

    dit.to_empty(device="cpu")  # _apply preserves recurse=True
    assert len(dit._rope_cache) == 0


# endregion


# region 4. Qwen-Image v1 attention override propagation, caching & pre-head seam


def test_flux_adds_guidance_before_the_pooled_text_in_half_precision():
    torch.manual_seed(0)
    model = _tiny_flux().to(torch.bfloat16)
    vec, y, guidance = torch.randn(2, 32, dtype=torch.bfloat16), torch.randn(2, 16, dtype=torch.bfloat16), torch.tensor([3.5, 3.5])
    with torch.inference_mode():
        expected = vec + model.guidance_in(timestep_embedding(guidance.to(torch.bfloat16), 256).to(torch.bfloat16))
        expected = expected + model.vector_in(y)
        assert torch.equal(model._add_extra_vec(vec, 2, y, guidance), expected)


def test_qwen_override_propagation_caching_ref_methods_and_pre_head_seam(monkeypatch):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    dit = _tiny_qwen()
    cap = match_spectrum_capability(dit)
    assert cap is get_dit_capability("qwen_image_diffusers")

    x = torch.randn(2, 4, 1, 8, 8)
    t = torch.tensor([0.5, 0.5])
    ctx = torch.randn(2, 6, 16)

    seen_blocks: list[int] = []

    def override(func, q, k, v, heads, mask=None, **kwargs):
        seen_blocks.append(kwargs["transformer_options"]["block_index"])
        return func(q, k, v, heads, mask=mask, **kwargs)

    captured: list[torch.Tensor] = []
    handle = dit.qwen_final_input.register_forward_pre_hook(lambda _m, a: captured.append(a[0].detach().clone()))
    try:
        with torch.inference_mode():
            opts = {"optimized_attention_override": override}
            out_override = dit(x, t, ctx, transformer_options=opts)
            assert seen_blocks == [0, 1]
            assert "block_index" not in opts

            out1 = dit(x, t, ctx)
            with patch.object(dit.pe_embedder, "forward", wraps=dit.pe_embedder.forward) as pe_spy, patch.object(dit.txt_in, "forward", wraps=dit.txt_in.forward) as txt_spy:
                out2 = dit(x, t, ctx.clone())
                assert pe_spy.call_count == 0
                assert txt_spy.call_count == 0
    finally:
        handle.remove()

    torch.testing.assert_close(out_override, out1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out2, out1)

    with torch.inference_mode():
        replayed = dit.compute_qwen_final(captured[-1], t, tuple(x.shape))
        torch.testing.assert_close(replayed, out1, rtol=1e-5, atol=1e-5)

    # Ref positioning method ("index" vs "offset") must not collide in RoPE cache
    refs = [torch.randn(1, 4, 1, 4, 4), torch.randn(1, 4, 1, 4, 4)]
    monkeypatch.setattr(dynamic_args, "ref_latents", refs)
    dit.clear_caches()
    with torch.inference_mode():
        out_index = dit(x[:1], t[:1], ctx[:1], ref_latents_method="index")
        out_offset = dit(x[:1], t[:1], ctx[:1], ref_latents_method="offset")
        assert not torch.allclose(out_index, out_offset)
        with patch.object(dit.pe_embedder, "forward", wraps=dit.pe_embedder.forward) as pe_spy:
            out_offset2 = dit(x[:1], t[:1], ctx[:1], ref_latents_method="offset")
            assert pe_spy.call_count == 0
        torch.testing.assert_close(out_offset2, out_offset)

    dit.to_empty(device="cpu")  # _apply preserves recurse=True
    assert len(dit._rope_cache) == 0

    # Subclasses bypassing QwenImageTransformer2DModel.__init__ (e.g. NunchakuQwenImageTransformer2DModel)
    # must still support .to() / _apply() without AttributeError in clear_caches().
    class _BareQwenSubclass(QwenImageTransformer2DModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.dummy = nn.Linear(4, 4)

    bare = _BareQwenSubclass()
    bare.to(torch.device("cpu"))
    bare.to_empty(device="cpu")


# endregion


# region 5. FLUX.3 block_index propagation, Z-Image & MOSS fused ops


def test_flux3_sets_block_index_without_mutating_caller_options(monkeypatch):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    dit = Flux3(hidden_size=32, num_heads=2, depth=1, depth_single_blocks=2, in_channels=8, context_in_dim=16, mlp_ratio=2.0, axes_dim=(4, 4, 4, 4)).eval()
    seen: list[int] = []

    def override(func, q, k, v, heads, mask=None, **kwargs):
        opts = kwargs.get("transformer_options", {})
        if opts.get("block_type") == "single":
            seen.append(opts["block_index"])
        return func(q, k, v, heads, mask=mask, **kwargs)

    caller_opts = {"optimized_attention_override": override}
    with torch.inference_mode():
        out = dit(torch.randn(1, 8, 4, 4), torch.tensor([0.5]), torch.randn(1, 4, 16), transformer_options=caller_opts)
    assert out.shape == (1, 8, 4, 4)
    assert seen == [0, 1]
    assert "block_index" not in caller_opts


def test_zimage_and_moss_forward_with_fused_helpers(monkeypatch):
    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    monkeypatch.setattr(dynamic_args, "zimage", False, raising=False)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        zdit = NextDiT(
            patch_size=2,
            in_channels=4,
            dim=32,
            n_layers=2,
            n_refiner_layers=1,
            n_heads=2,
            multiple_of=8,
            ffn_dim_multiplier=2.0,
            qk_norm=True,
            cap_feat_dim=16,
            axes_dims=(4, 6, 6),
            z_image_modulation=True,
        ).eval()
        moss = MOSSImage(dim=32, ffn_dim=64, num_heads=2, num_layers=1, text_dim=16, latent_channels=8).eval()
    with torch.no_grad():
        for model in (zdit, moss):
            for p in model.parameters():
                p.normal_(0.0, 0.02)
    with (
        torch.inference_mode(),
        patch("backend.nn.lumina.fused_rms_adaln", wraps=_cuda_fusion.fused_rms_adaln) as rms_adaln_spy,
        patch("backend.nn.lumina.fused_rms_gated_residual", wraps=_cuda_fusion.fused_rms_gated_residual) as rms_res_spy,
        patch("backend.nn.moss_image.fused_situ", wraps=_cuda_fusion.fused_situ) as situ_spy,
    ):
        z_out = zdit(torch.randn(1, 4, 8, 8), torch.tensor([0.5]), torch.randn(1, 5, 16))
        m_out = moss(torch.randn(1, 8, 4, 4), torch.tensor([0.5]), torch.randn(1, 4, 16))
        assert rms_adaln_spy.call_count > 0
        assert rms_res_spy.call_count > 0
        assert situ_spy.call_count > 0
    assert z_out.shape == (1, 4, 8, 8) and torch.isfinite(z_out).all()
    assert m_out.shape == (1, 8, 4, 4) and torch.isfinite(m_out).all()


# endregion


# region 6. SDXL UNet attention override routing & cross-attn K/V cache


def test_sdxl_unet_override_routing_and_cross_attn_kv_cache(monkeypatch):
    unet = _tiny_sdxl_unet()
    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor([500.0, 500.0])
    ctx = torch.randn(2, 5, 16)
    y = torch.randn(2, 16)

    override_calls = 0

    def override(func, q, k, v, heads, mask=None, **kwargs):
        nonlocal override_calls
        override_calls += 1
        assert "block" in kwargs["transformer_options"]
        return func(q, k, v, heads, mask=mask, **kwargs)

    with torch.inference_mode():
        out_override = unet(x, t, context=ctx, y=y, transformer_options={"optimized_attention_override": override})
    assert override_calls > 0

    unet.clear_caches()
    monkeypatch.setenv("REMI_SDXL_CA_KV_CACHE", "0")
    with torch.inference_mode():
        ref = unet(x, t, context=ctx, y=y)
    monkeypatch.delenv("REMI_SDXL_CA_KV_CACHE")

    with torch.inference_mode():
        step1 = unet(x, t, context=ctx, y=y)
    torch.testing.assert_close(step1, ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_override, ref, rtol=0.0, atol=0.0)
    assert len(unet._ca_kv_store) > 0

    # Step 2 with cloned context hits attn2 K/V cache
    attn2 = next(m.attn2 for m in unet.modules() if hasattr(m, "attn2"))
    with torch.inference_mode(), patch.object(attn2.to_k, "forward", wraps=attn2.to_k.forward) as k_spy, patch.object(attn2.to_v, "forward", wraps=attn2.to_v.forward) as v_spy:
        step2 = unet(x, t, context=ctx.clone(), y=y)
        assert k_spy.call_count == 0
        assert v_spy.call_count == 0
    torch.testing.assert_close(step2, ref, rtol=0.0, atol=0.0)

    # attn1_patch replacing context with value=None must NEVER read/pollute the outer K/V cache
    scale_holder = [1.0]

    def attn1_replace_ctx(q, _k, _v, _extra):
        return q, q * scale_holder[0], None

    with torch.inference_mode():
        out_p1 = unet(x, t, context=ctx, y=y, transformer_options={"patches": {"attn1_patch": [attn1_replace_ctx]}})
        scale_holder[0] = 3.0
        out_p2 = unet(x, t, context=ctx, y=y, transformer_options={"patches": {"attn1_patch": [attn1_replace_ctx]}})
        monkeypatch.setenv("REMI_SDXL_CA_KV_CACHE", "0")
        out_p2_ref = unet(x, t, context=ctx, y=y, transformer_options={"patches": {"attn1_patch": [attn1_replace_ctx]}})
    torch.testing.assert_close(out_p2, out_p2_ref, rtol=0.0, atol=0.0)
    assert not torch.allclose(out_p1, out_p2)

    # Mutating weight (LoRA merge) invalidates cache automatically
    monkeypatch.delenv("REMI_SDXL_CA_KV_CACHE")
    with torch.no_grad():
        attn2.to_k.weight.add_(0.1)
    with torch.inference_mode():
        after_lora = unet(x, t, context=ctx, y=y)
    monkeypatch.setenv("REMI_SDXL_CA_KV_CACHE", "0")
    with torch.inference_mode():
        after_lora_ref = unet(x, t, context=ctx, y=y)
    torch.testing.assert_close(after_lora, after_lora_ref, rtol=0.0, atol=0.0)

    # Eviction and _apply(recurse=True) via to_empty
    monkeypatch.delenv("REMI_SDXL_CA_KV_CACHE")
    with torch.inference_mode():
        unet(x, t, context=torch.randn(2, 5, 16), y=y)
        unet(x, t, context=torch.randn(2, 5, 16), y=y)
        unet(x, t, context=torch.randn(2, 5, 16), y=y)
    # Low free CUDA VRAM proactively sheds the K/V cache and skips caching
    fake_cuda_ctx = SimpleNamespace(device=torch.device("cuda", 0))
    with torch.inference_mode(), patch("backend.nn.unet.torch.is_tensor", return_value=True), patch("backend.nn.unet.memory_management.get_free_memory", return_value=1024):
        assert unet._prepare_ca_kv_cache(fake_cuda_ctx, {}) is None
    assert len(unet._ca_kv_store) == 0 and unet._ca_kv_budget[0] == 0

    # _apply(recurse=True) via to_empty clears caches cleanly
    with torch.inference_mode():
        unet(x, t, context=ctx, y=y)
    assert unet._ca_kv_budget[0] > 0
    unet.to_empty(device="cpu")
    assert len(unet._ca_kv_store) == 0 and unet._ca_kv_budget[0] == 0
