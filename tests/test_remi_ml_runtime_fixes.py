"""Regression and pinning tests for ML runtime, quantization, and attention fixes."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from backend import memory_management, operations
from backend import operations_mixed_precision as omp
from backend.attention import attention_basic, attention_pytorch
from backend.nn.anima import Anima
from backend.nn.anima_quant import (
    ANIMA_QUANT_INT8_CONVROT,
    ANIMA_QUANT_SCALED_FP8,
    int8_matmul_available,
    keep_sensitive_weights_precise,
    quantize_on_load,
    scale_fp8_state_dict,
)
from backend.patcher.vae import VAE
from backend.quant_ops import (
    RowWiseFP8E4M3Layout,
    TensorCoreFP8E4M3Layout,
    TensorCoreMXFP8Layout_,
    TensorCoreNVFP4Layout_,
)
from backend.state_dict import detect_quantization

ROOT = Path(__file__).resolve().parents[1]
HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
_ANIMA_CFG = {
    "in_channels": 4,
    "out_channels": 4,
    "patch_spatial": 2,
    "patch_temporal": 1,
    "model_channels": 256,
    "crossattn_emb_channels": 256,
    "adaln_lora_dim": 32,
    "num_blocks": 3,
    "num_heads": 2,
}


def _tiny_anima_state_dict() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(13)
    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=True):
        shapes = {k: v.shape for k, v in Anima(**_ANIMA_CFG).state_dict().items()}
    return {k: (torch.randn(shape, generator=gen) * 0.02).to(torch.bfloat16) for k, shape in shapes.items()}


# ---------------------------------------------------------------------------
# MPS INT8-ConvRot enablement, FP8 fallback, CPU dequant
# ---------------------------------------------------------------------------


def test_quantize_on_load_mps_int8_and_scaled_fp8_fallback(monkeypatch):
    mps = torch.device("mps")
    monkeypatch.setattr(memory_management, "should_use_bf16", lambda dev: True)
    monkeypatch.setattr(memory_management, "supports_cast", lambda dev, dt: getattr(dev, "type", None) != "mps")

    base = _tiny_anima_state_dict()

    # INT8-ConvRot on MPS runs rotation on CPU while keeping supports_int8_compute("mps") == False
    int8_calls: list[torch.device | None] = []
    from backend.nn import anima_quant

    orig_convrot = anima_quant.quantize_int8_convrot_state_dict

    def spy_convrot(sd, *, device=None):
        int8_calls.append(device)
        return orig_convrot(sd, device=device)

    monkeypatch.setattr(anima_quant, "quantize_int8_convrot_state_dict", spy_convrot)

    sd_int8 = {k: v.clone() for k, v in base.items()}
    quantize_on_load(sd_int8, ANIMA_QUANT_INT8_CONVROT, mps)
    assert int8_calls == [memory_management.cpu]
    assert any(v.dtype == torch.int8 for v in sd_int8.values())
    assert int8_matmul_available(mps) is False
    assert memory_management.supports_int8_compute(mps) is False

    # scaled_fp8 on MPS falls back cleanly to INT8-ConvRot (0 float8 tensors)
    sd_fp8 = {k: v.clone() for k, v in base.items()}
    quantize_on_load(sd_fp8, ANIMA_QUANT_SCALED_FP8, mps)
    assert not any(v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) for v in sd_fp8.values())
    assert any(v.dtype == torch.int8 for v in sd_fp8.values())
    assert detect_quantization(sd_fp8, is_unet=True) is not None


@pytest.mark.skipif(not HAS_MPS, reason="Requires Apple Silicon MPS")
def test_mps_real_quantize_on_load_and_scale_fp8_and_loader_fallback(monkeypatch):
    import backend.args
    from backend import loader

    mps = torch.device("mps")
    base = _tiny_anima_state_dict()

    sd_fp8 = {k: v.clone() for k, v in base.items()}
    quantize_on_load(sd_fp8, ANIMA_QUANT_SCALED_FP8, mps)
    assert not any(v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) for v in sd_fp8.values())

    # Direct scale_fp8_state_dict with device=mps must not raise Undefined type Float8_e4m3fn
    sd_direct = {k: v.clone() for k, v in base.items()}
    n = scale_fp8_state_dict(sd_direct, fp8_matmul=False, device=mps)
    assert n > 0
    assert all(v.device.type == "cpu" for v in sd_direct.values())

    # On-the-fly FP8 storage override targeting MPS falls back cleanly to computation_dtype (BF16)
    monkeypatch.setattr(memory_management, "get_torch_device", lambda: mps)
    monkeypatch.setattr(memory_management, "unet_offload_device", lambda: memory_management.cpu)
    monkeypatch.setattr(memory_management, "unet_initial_load_device", lambda parameters, dtype: mps)
    monkeypatch.setattr(backend.args.dynamic_args, "anima_quant", None)
    monkeypatch.setattr(backend.args.dynamic_args, "forge_unet_storage_dtype", torch.float8_e4m3fn)
    monkeypatch.setattr(backend.args.dynamic_args, "ops", None)

    guess = SimpleNamespace(unet_config=dict(_ANIMA_CFG), nunchaku=False, supported_inference_dtypes=[torch.bfloat16, torch.float32])
    model = loader.load_huggingface_component(guess, "transformer", "diffusers", "CosmosTransformer3DModel", "/unused", {k: v.clone() for k, v in base.items()})
    assert model.storage_dtype == torch.bfloat16
    assert model.blocks[2].mlp.layer1.weight.device.type == "mps"
    assert model.blocks[2].mlp.layer1.weight.dtype == torch.bfloat16


@pytest.mark.skipif(not HAS_MPS, reason="Requires Apple Silicon MPS")
@pytest.mark.parametrize(
    ("fmt", "layout_cls"),
    [
        ("float8_e4m3fn", TensorCoreFP8E4M3Layout),
        ("float8_e4m3fn_rowwise", RowWiseFP8E4M3Layout),
        ("nvfp4", TensorCoreNVFP4Layout_),
        ("mxfp8", TensorCoreMXFP8Layout_),
    ],
)
def test_prequantized_fp8_nvfp4_dequants_on_cpu_for_mps_linear(fmt, layout_cls):
    mps = torch.device("mps")
    ops = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=True, disabled=[])
    w = torch.randn(128, 256, dtype=torch.bfloat16)
    qd, params = layout_cls.quantize(w, scale="recalculate")
    sd = {
        "weight": qd,
        "comfy_quant": torch.tensor(list(json.dumps({"format": fmt}).encode()), dtype=torch.uint8),
    }
    if "input_scale" in omp.QUANT_ALGOS[fmt]["parameters"]:
        sd["input_scale"] = torch.ones((), dtype=torch.float32)
    if fmt == "nvfp4":
        sd["weight_scale_2"] = params.scale
        sd["weight_scale"] = params.block_scale
    else:
        sd["weight_scale"] = params.scale

    layer = ops.Linear(256, 128, bias=False, device=mps, dtype=torch.bfloat16)
    layer.load_state_dict(sd)
    assert not isinstance(layer.weight, omp.QuantizedTensor)
    assert layer.weight.device.type == "mps"
    assert layer.weight.dtype == torch.bfloat16

    x = torch.randn(2, 8, 256, device=mps, dtype=torch.bfloat16)
    with torch.inference_mode():
        out = layer(x)
    assert out.device.type == "mps"
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not HAS_MPS, reason="Requires Apple Silicon MPS")
def test_fp8_embedding_and_keep_sensitive_and_cast_to_on_mps():
    mps = torch.device("mps")
    ops = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=True, disabled=[])
    emb = ops.Embedding(16, 8)
    qd, _ = TensorCoreFP8E4M3Layout.quantize(torch.randn(16, 8, dtype=torch.bfloat16), scale=1.0)
    emb.load_state_dict(
        {
            "weight": qd,
            "weight_scale": torch.ones((), dtype=torch.float32),
            "comfy_quant": torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8),
        }
    )
    out = emb(torch.tensor([[0, 2, 5]], device=mps))
    assert out.device.type == "mps"
    assert torch.isfinite(out).all()

    # cast_to on MPS FP8 tensor falls back via CPU without Float8_e4m3fn error
    mps_fp8 = qd.to(device=mps)
    casted = memory_management.cast_to(mps_fp8, dtype=torch.bfloat16, device=mps)
    assert casted.device.type == "mps" and casted.dtype == torch.bfloat16

    # keep_sensitive_weights_precise handles MPS FP8 parameter cleanly
    mod = torch.nn.Module()
    mod.norm = torch.nn.LayerNorm(8)
    mod.norm.weight = torch.nn.Parameter(torch.zeros(8, dtype=torch.float8_e4m3fn).to(device=mps), requires_grad=False)
    assert keep_sensitive_weights_precise(mod, torch.bfloat16) >= 1
    assert mod.norm.weight.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# Opt-in REMI_MPS_SDPA=1 + 2D (B, K) padding mask fix
# ---------------------------------------------------------------------------


def test_mps_sdpa_opt_in_policy_default_off_and_env_opt_in():
    assert memory_management._should_enable_mps_sdpa(True, {}) is False
    assert memory_management._should_enable_mps_sdpa(True, {"REMI_MPS_SDPA": "0"}) is False
    assert memory_management._should_enable_mps_sdpa(False, {"REMI_MPS_SDPA": "1"}) is False
    assert memory_management._should_enable_mps_sdpa(True, {"REMI_MPS_SDPA": "1"}) is True

    if HAS_MPS:
        env_off = {k: v for k, v in os.environ.items() if k != "REMI_MPS_SDPA"}
        res_off = subprocess.run(
            [sys.executable, "-c", "from backend import memory_management; print(memory_management.pytorch_attention_enabled())"],
            cwd=ROOT,
            env=env_off,
            check=True,
            capture_output=True,
            text=True,
        )
        assert res_off.stdout.strip().endswith("False")

        env_on = {**env_off, "REMI_MPS_SDPA": "1"}
        res_on = subprocess.run(
            [sys.executable, "-c", "from backend import memory_management; print(memory_management.pytorch_attention_enabled())"],
            cwd=ROOT,
            env=env_on,
            check=True,
            capture_output=True,
            text=True,
        )
        assert res_on.stdout.strip().endswith("True")


@pytest.mark.parametrize("device_name", ["cpu", *(["mps"] if HAS_MPS else [])])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_attention_pytorch_2d_bk_and_qk_masks_match_basic(device_name, dtype):
    dev = torch.device(device_name)
    gen = torch.Generator().manual_seed(21)
    b, q_len, k_len, heads, dim_head = 2, 32, 16, 4, 32
    q = torch.randn(b, q_len, heads * dim_head, generator=gen).to(device=dev, dtype=dtype)
    k = torch.randn(b, k_len, heads * dim_head, generator=gen).to(device=dev, dtype=dtype)
    v = torch.randn(b, k_len, heads * dim_head, generator=gen).to(device=dev, dtype=dtype)

    # 2D (B, K) boolean key-padding mask (previously crashed in attention_pytorch)
    mask_bk = torch.ones(b, k_len, dtype=torch.bool, device=dev)
    mask_bk[0, 10:] = False
    mask_bk[1, 6:] = False
    out_sdpa = attention_pytorch(q, k, v, heads, mask=mask_bk)
    out_basic = attention_basic(q, k, v, heads, mask=mask_bk)
    assert torch.isfinite(out_sdpa).all()
    torch.testing.assert_close(out_sdpa.float(), out_basic.float(), atol=2e-2, rtol=2e-2)

    # 2D (Q, K) boolean mask
    mask_qk = torch.ones(q_len, k_len, dtype=torch.bool, device=dev)
    mask_qk[:, 8:] = False
    out_sdpa_qk = attention_pytorch(q, k, v, heads, mask=mask_qk)
    out_basic_qk = attention_basic(q, k, v, heads, mask=mask_qk)
    torch.testing.assert_close(out_sdpa_qk.float(), out_basic_qk.float(), atol=2e-2, rtol=2e-2)

    # 2D (B, K) when B == Q (edge case: must treat as (B, 1, 1, K) matching attention_basic)
    q_sq = q[:, :b, :]
    out_sdpa_sq = attention_pytorch(q_sq, k, v, heads, mask=mask_bk)
    out_basic_sq = attention_basic(q_sq, k, v, heads, mask=mask_bk)
    torch.testing.assert_close(out_sdpa_sq.float(), out_basic_sq.float(), atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# denoising_strength == 0 + img2img_fix_steps & scheduler n <= 0
# ---------------------------------------------------------------------------


def test_setup_img2img_steps_and_schedulers_guard_zero_denoise(monkeypatch):
    from remi.testing import webui_state

    with webui_state():
        from modules import shared
        from modules.sd_samplers_common import setup_img2img_steps
        from modules.sd_schedulers import ddim_scheduler, kl_optimal, linear_quadratic, simple_scheduler, turbo_scheduler

        monkeypatch.setattr(shared.opts, "img2img_fix_steps", True, raising=False)
        steps, t_enc = setup_img2img_steps(SimpleNamespace(denoising_strength=0.0, steps=20))
        assert steps >= 1
        assert 0 <= t_enc < steps

        steps_neg, t_enc_neg = setup_img2img_steps(SimpleNamespace(denoising_strength=-0.5, steps=10))
        assert steps_neg >= 1 and t_enc_neg == 0

        inner = SimpleNamespace(
            sigmas=torch.linspace(0.0, 1.0, 1000),
            inner_model=SimpleNamespace(
                forge_objects=SimpleNamespace(
                    unet=SimpleNamespace(
                        model=SimpleNamespace(predictor=SimpleNamespace(sigmas=torch.linspace(0.0, 1.0, 1000)))
                    )
                )
            ),
        )
        for sched_fn in (simple_scheduler, turbo_scheduler, ddim_scheduler):
            out = sched_fn(0, 0.0, 1.0, inner, "cpu")
            assert out.numel() >= 1 and torch.isfinite(out).all()
        assert kl_optimal(0, 0.01, 14.0, "cpu").numel() >= 1
        assert linear_quadratic(0, 0.0, 1.0, "cpu").numel() >= 1


# ---------------------------------------------------------------------------
# Txt2Img.close() preserves 3-slot cached_hr_c / cached_hr_uc
# ---------------------------------------------------------------------------


def test_txt2img_close_preserves_three_slot_hr_cond_cache(monkeypatch):
    from remi.testing import webui_state

    with webui_state():
        from modules import shared
        from modules.processing import StableDiffusionProcessingTxt2Img as Txt2Img

        orig_c = list(Txt2Img.cached_hr_c)
        orig_uc = list(Txt2Img.cached_hr_uc)
        try:
            monkeypatch.setattr(shared.opts, "persistent_cond_cache", False, raising=False)
            p = Txt2Img.__new__(Txt2Img)
            p.c = p.uc = p.hr_c = p.hr_uc = p.sd_model = None
            p.close()
            assert Txt2Img.cached_hr_c == [None, None, None]
            assert Txt2Img.cached_hr_uc == [None, None, None]
        finally:
            Txt2Img.cached_hr_c = orig_c
            Txt2Img.cached_hr_uc = orig_uc


# ---------------------------------------------------------------------------
# VAE.clone() copies geometry & dim attributes
# ---------------------------------------------------------------------------


def test_vae_clone_copies_geometry_and_dim_attrs():
    v = VAE(no_init=True)
    v.patcher = SimpleNamespace(clone=lambda: "cloned_patcher")
    v.output_channels = 4
    v.memory_used_encode = lambda *_a: 1
    v.memory_used_decode = lambda *_a: 1
    v.downscale_ratio = (lambda a: a, 8, 8)
    v.upscale_ratio = (lambda a: a, 8, 8)
    v.upscale_index_formula = (4, 8, 8)
    v.downscale_index_formula = (4, 8, 8)
    v.latent_dim = 3
    v.latent_channels = 16
    v.first_stage_model = object()
    v.device = torch.device("cpu")
    v.vae_dtype = torch.float32
    v.output_device = torch.device("cpu")
    v.is_wan = True
    v.pad_channel_value = 1.0

    vc = v.clone()
    assert vc.upscale_ratio is v.upscale_ratio
    assert vc.upscale_index_formula == (4, 8, 8)
    assert vc.downscale_index_formula == (4, 8, 8)
    assert vc.latent_dim == 3
    assert vc.pad_channel_value == 1.0


# ---------------------------------------------------------------------------
# QwenImage.get_learned_conditioning_with_image preserves batch > 1
# ---------------------------------------------------------------------------


def test_qwen_image_preserves_per_item_prompt_batch():
    from backend.args import dynamic_args
    from backend.diffusion_engine.qwen import QwenImage

    engine = object.__new__(QwenImage)
    recorded: list[tuple[list[str], int]] = []
    engine.encode_vision = lambda img, idx, single=False, latent=True: (img, img if latent else None, f"Picture {idx + 1}: <vision>")
    engine.text_processing_engine_qwen = lambda prompts, images=None, vision_in_template=True: (
        recorded.append((list(prompts), len(images or []))),
        [torch.ones(1, 2, 4) for _ in prompts],
    )[1]

    orig_refs = list(dynamic_args.ref_latents)
    try:
        ref = torch.zeros(1, 16, 16, 3)
        out = engine.get_learned_conditioning_with_image(["first prompt", "second prompt"], [ref])
        assert len(out) == 2
        assert recorded == [(["Picture 1: <vision>first prompt", "Picture 1: <vision>second prompt"], 1)]
    finally:
        dynamic_args.ref_latents = orig_refs


# ---------------------------------------------------------------------------
# ZImage.clear_references() resets dynamic_args.zimage
# ---------------------------------------------------------------------------


def test_zimage_clear_references_resets_dynamic_args_flag():
    from backend.args import dynamic_args
    from backend.diffusion_engine.zimage import ZImage

    engine = object.__new__(ZImage)
    engine.ref_latents = [torch.zeros(1, 16, 4, 4)]
    engine.ini_latent = torch.zeros(1, 16, 4, 4)
    engine.forge_objects = SimpleNamespace(
        clip=SimpleNamespace(patcher=None),
        unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=SimpleNamespace(clear_caches=lambda: None))),
    )
    engine.text_processing_engine_qwen = lambda prompt: prompt

    orig_zimage = getattr(dynamic_args, "zimage", False)
    orig_refs = list(dynamic_args.ref_latents)
    try:
        # Mock load_model_gpu via memory_management attribute not needed if we test get_learned_conditioning + clear_references
        dynamic_args.zimage = True
        dynamic_args.ref_latents = [torch.zeros(1, 16, 4, 4)]
        engine.clear_references()
        assert dynamic_args.zimage is False
        assert dynamic_args.ref_latents == []
    finally:
        dynamic_args.zimage = orig_zimage
        dynamic_args.ref_latents = orig_refs


# ---------------------------------------------------------------------------
# Content-safe & ref-lifetime-safe vision / DiT cache keys
# ---------------------------------------------------------------------------


def test_krea2_vision_cache_rejects_gc_id_reuse_and_in_place_mutation():
    from backend.args import dynamic_args
    from backend.diffusion_engine.krea import Krea2

    encode_calls = 0

    class _FakeKrea(Krea2):
        def encode_vision(self, image: torch.Tensor, target=None, **_kwargs):
            nonlocal encode_calls
            encode_calls += 1
            return image.clone(), torch.full((1, 16, 1, 2, 2), float(encode_calls))

    engine = object.__new__(_FakeKrea)
    engine._vision_cache = None
    engine.text_processing_engine_qwen = lambda prompt, images=None: list(prompt)

    orig_refs = list(dynamic_args.ref_latents)
    try:
        img1 = torch.zeros(1, 8, 8, 3)
        engine.get_learned_conditioning_with_image(["p1"], [img1])
        assert encode_calls == 1

        # Identical pixels hit cache
        engine.get_learned_conditioning_with_image(["p2"], [img1.clone()])
        assert encode_calls == 1

        # In-place mutation must invalidate cache
        img1.fill_(1.0)
        engine.get_learned_conditioning_with_image(["p3"], [img1])
        assert encode_calls == 2

        # Force GC id() reuse with different content -> must NOT hit stale cache
        old_id = id(img1)
        del img1
        gc.collect()
        img2 = torch.full((1, 8, 8, 3), 2.0)
        # Regardless of whether Python reused old_id, content digest guarantees cache miss
        _ = old_id
        engine.get_learned_conditioning_with_image(["p4"], [img2])
        assert encode_calls == 3
    finally:
        dynamic_args.ref_latents = orig_refs


def test_krea_nn_and_qwen21_nn_caches_guard_weight_weakrefs():
    from backend.nn.krea import SingleStreamDiT
    from backend.nn.qwen21 import QwenImage21Transformer2DModel

    with operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float32, manual_cast_enabled=False):
        krea_dit = SingleStreamDiT(features=256, tdim=64, txtdim=160, heads=8, kvheads=4, layers=1, patch=2, channels=4, txtlayers=2, txtheads=4, txtkvheads=4).eval()
        qwen_dit = QwenImage21Transformer2DModel(
            in_channels=16,
            out_channels=16,
            num_layers=1,
            attention_head_dim=32,
            num_attention_heads=4,
            context_in_dim=64,
            axes_dims_rope=(8, 12, 12),
            fused_mlp=False,
        ).eval()
    with torch.no_grad():
        for p in krea_dit.parameters():
            p.normal_(0.0, 0.02)
        for p in qwen_dit.parameters():
            p.normal_(0.0, 0.02)

    ctx = torch.randn(1, 4, 2, 160)
    with torch.inference_mode():
        out1 = krea_dit._encode_context_cached(ctx, torch.float32, {})
        assert len(krea_dit._txt_cache) == 1
        # Replacing the cached weight parameter breaks its weakref -> cache miss
        krea_dit.txtfusion.projector.weight = torch.nn.Parameter(torch.randn_like(krea_dit.txtfusion.projector.weight))
        gc.collect()
        out2 = krea_dit._encode_context_cached(ctx, torch.float32, {})
        assert out2 is not out1

    q_ctx = torch.randn(1, 4, 64)
    with torch.inference_mode():
        res1 = qwen_dit._get_prefix_kv(1, (0, 0), torch.device("cpu"), torch.float32, q_ctx, [], [], {})
        assert res1 is not None
        assert len(qwen_dit._prefix_kv_cache) == 1
        entry = next(iter(qwen_dit._prefix_kv_cache.values()))
        assert "weight_weakrefs" in entry and all(wr() is not None for wr in entry["weight_weakrefs"])
        qwen_dit.txt_in.in_layer.weight = torch.nn.Parameter(torch.randn_like(qwen_dit.txt_in.in_layer.weight))
        gc.collect()
        res2 = qwen_dit._get_prefix_kv(1, (0, 0), torch.device("cpu"), torch.float32, q_ctx, [], [], {})
        assert res2 is not None and res2[0] is not res1[0]


def test_qwen21_vision_cache_rejects_gc_id_reuse_and_in_place_mutation(monkeypatch):
    from types import SimpleNamespace

    from backend.args import dynamic_args
    from backend.diffusion_engine.qwen21 import QwenImage21
    from modules import shared

    encode_calls = 0

    class _FakeQwen21(QwenImage21):
        def encode_vision(self, image: torch.Tensor, target=None, **_kwargs):
            nonlocal encode_calls
            encode_calls += 1
            return image.clone(), torch.full((1, 64, 1, 2, 2), float(encode_calls))

    engine = object.__new__(_FakeQwen21)
    engine._vision_cache = None
    engine.text_processing_engine_qwen = lambda prompt, images=None: list(prompt)

    if getattr(shared, "opts", None) is None:
        monkeypatch.setattr(shared, "opts", SimpleNamespace(reference_max_side=1024), raising=False)
    else:
        monkeypatch.setattr(shared.opts, "reference_max_side", 1024, raising=False)
    orig_refs = list(dynamic_args.ref_latents)
    try:
        img1 = torch.zeros(1, 8, 8, 4)
        engine.get_learned_conditioning_with_image(["p1"], [img1])
        assert encode_calls == 1

        engine.get_learned_conditioning_with_image(["p2"], [img1.clone()])
        assert encode_calls == 1

        img1.fill_(1.0)
        engine.get_learned_conditioning_with_image(["p3"], [img1])
        assert encode_calls == 2

        del img1
        gc.collect()
        img2 = torch.full((1, 8, 8, 4), 2.0)
        engine.get_learned_conditioning_with_image(["p4"], [img2])
        assert encode_calls == 3

        monkeypatch.setattr(shared.opts, "reference_max_side", 512, raising=False)
        engine.get_learned_conditioning_with_image(["p5"], [img2])
        assert encode_calls == 4
    finally:
        dynamic_args.ref_latents = orig_refs


def test_using_forge_operations_restores_global_state():
    from backend.nn.qwen21_vae import Wan22VAE

    prev = (operations.current_device, operations.current_dtype, operations.current_manual_cast_enabled)
    try:
        with pytest.raises(RuntimeError, match="boom"), operations.using_forge_operations(device=torch.device("cpu"), dtype=torch.float8_e4m3fn, manual_cast_enabled=True):
            assert operations.current_dtype is torch.float8_e4m3fn
            raise RuntimeError("boom")
        assert (operations.current_device, operations.current_dtype, operations.current_manual_cast_enabled) == prev
        vae = Wan22VAE(dim=8, dec_dim=8, z_dim=8, dim_mult=[1, 2, 2], num_res_blocks=1, attn_scales=[], temporal_downsample=[False, False], dropout=0.0, image_channels=4, patch_size=1, temporal_kernel=1)
        assert vae.encoder.conv1.weight.dtype == torch.float32
    finally:
        operations.current_device, operations.current_dtype, operations.current_manual_cast_enabled = prev


def test_cast_to_mps_unsupported_target_dtype_stages_via_cpu(monkeypatch):
    src = torch.ones((2, 2), dtype=torch.bfloat16)
    staged_devices: list[str] = []

    class _FakeTensor:
        def __init__(self, t: torch.Tensor, dev_type: str):
            self._t = t
            self.device = SimpleNamespace(type=dev_type)
            self.dtype = t.dtype

        def cpu(self):
            staged_devices.append("cpu")
            return _FakeTensor(self._t.cpu(), "cpu")

        def to(self, *args, dtype=None, device=None, copy=False, **kwargs):
            if self.device.type == "mps" and dtype == torch.float8_e4m3fn:
                raise RuntimeError("Undefined type Float8_e4m3fn")
            out_t = self._t.to(dtype=dtype) if dtype is not None else self._t
            out_dev = getattr(device, "type", self.device.type) if device is not None else self.device.type
            return _FakeTensor(out_t, out_dev)

    monkeypatch.setattr(memory_management, "is_device_mps", lambda dev: getattr(dev, "type", None) == "mps")
    monkeypatch.setattr(memory_management, "supports_cast", lambda dev, dt: not (getattr(dev, "type", None) == "mps" and dt in (torch.float8_e4m3fn, torch.float8_e5m2)))

    fake_mps = _FakeTensor(src, "mps")
    res = memory_management.cast_to(fake_mps, dtype=torch.float8_e4m3fn)
    assert staged_devices == ["cpu"]
    assert res.device.type == "mps"
    assert res.dtype == torch.float8_e4m3fn

    res_same = memory_management.cast_to(fake_mps, dtype=torch.float8_e4m3fn, device=SimpleNamespace(type="mps"))
    assert res_same.device.type == "mps"
    assert res_same.dtype == torch.float8_e4m3fn


@pytest.mark.skipif(not HAS_MPS, reason="Requires Apple Silicon MPS")
def test_cast_to_mps_fp8_roundtrip_no_undefined_type_error():
    mps = torch.device("mps")
    w_bf16 = torch.randn(4, 4, device=mps, dtype=torch.bfloat16)

    w_fp8_none = memory_management.cast_to(w_bf16, dtype=torch.float8_e4m3fn, device=None)
    assert w_fp8_none.device.type == "mps"
    assert w_fp8_none.dtype == torch.float8_e4m3fn

    w_fp8_mps = memory_management.cast_to(w_bf16, dtype=torch.float8_e4m3fn, device=mps)
    assert w_fp8_mps.device.type == "mps"
    assert w_fp8_mps.dtype == torch.float8_e4m3fn

    w_back = memory_management.cast_to(w_fp8_mps, dtype=torch.bfloat16, device=mps)
    assert w_back.device.type == "mps"
    assert w_back.dtype == torch.bfloat16


@pytest.mark.skipif(not HAS_MPS, reason="Requires Apple Silicon MPS")
@pytest.mark.parametrize(
    ("fmt", "layout_cls"),
    [
        ("float8_e4m3fn", TensorCoreFP8E4M3Layout),
        ("float8_e4m3fn_rowwise", RowWiseFP8E4M3Layout),
        ("nvfp4", TensorCoreNVFP4Layout_),
        ("mxfp8", TensorCoreMXFP8Layout_),
    ],
)
def test_mps_string_device_and_cpu_to_mps_linear_no_fp8_error(fmt, layout_cls):
    ops_fp = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=True, disabled=[])
    ops_quant = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[])
    w = torch.randn(128, 256, dtype=torch.bfloat16)
    qd, params = layout_cls.quantize(w, scale="recalculate")
    sd_base = {
        "weight": qd,
        "comfy_quant": torch.tensor(list(json.dumps({"format": fmt}).encode()), dtype=torch.uint8),
    }
    if "input_scale" in omp.QUANT_ALGOS[fmt]["parameters"]:
        sd_base["input_scale"] = torch.ones((), dtype=torch.float32)
    if fmt == "nvfp4":
        sd_base["weight_scale_2"] = params.scale
        sd_base["weight_scale"] = params.block_scale
    else:
        sd_base["weight_scale"] = params.scale

    # 1. Loading directly with device="mps" string must dequantize on CPU without RuntimeError
    layer_str = ops_fp.Linear(256, 128, bias=False, device="mps", dtype=torch.bfloat16)
    layer_str.load_state_dict({k: v.clone() for k, v in sd_base.items()})
    assert not isinstance(layer_str.weight, omp.QuantizedTensor)
    assert layer_str.weight.device.type == "mps"

    x = torch.randn(2, 8, 256, device="mps", dtype=torch.bfloat16)
    with torch.inference_mode():
        out_str = layer_str(x)
    assert out_str.device.type == "mps" and torch.isfinite(out_str).all()

    # 2. Loading quantized on CPU (full_precision_mm=False) then moving .to("mps") must work cleanly
    layer_cpu = ops_quant.Linear(256, 128, bias=True, device="cpu", dtype=torch.bfloat16)
    sd_with_bias = {k: v.clone() for k, v in sd_base.items()}
    sd_with_bias["bias"] = torch.zeros(128, dtype=torch.bfloat16)
    layer_cpu.load_state_dict(sd_with_bias)
    assert isinstance(layer_cpu.weight, omp.QuantizedTensor)
    layer_cpu.to("mps")
    with torch.inference_mode():
        out_moved = layer_cpu(x)
    assert out_moved.device.type == "mps" and torch.isfinite(out_moved).all()

    # 3. Also verify weight_function (e.g. LoRA) path with MPS-moved FP8 QuantizedTensor
    layer_cpu.weight_function = [lambda wt: wt * 1.0]
    with torch.inference_mode():
        out_wf = layer_cpu(x)
    assert out_wf.device.type == "mps" and torch.isfinite(out_wf).all()


# ---------------------------------------------------------------------------
# MPS Embedding FP8 + weight_function & Linear int8_tensorwise (full_precision_mm=False)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MPS, reason="Requires Apple Silicon MPS")
@pytest.mark.parametrize("manual_cast", [False, True])
@pytest.mark.parametrize("move_to_mps", [False, True])
def test_mps_fp8_embedding_with_weight_function(manual_cast, move_to_mps):
    mps = torch.device("mps")
    ops = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[])
    emb = ops.Embedding(16, 8)
    emb.parameters_manual_cast = manual_cast
    qd, _ = TensorCoreFP8E4M3Layout.quantize(torch.randn(16, 8, dtype=torch.bfloat16), scale=1.0)
    emb.load_state_dict(
        {
            "weight": qd,
            "weight_scale": torch.ones((), dtype=torch.float32),
            "comfy_quant": torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8),
        }
    )
    if move_to_mps:
        emb.to(mps)

    idx = torch.tensor([[0, 2, 5]], device=mps)
    with torch.inference_mode():
        base_out = emb(idx)

    emb.weight_function = [lambda w: w * 2.0]
    with torch.inference_mode():
        wf_out = emb(idx)

    assert wf_out.device.type == "mps"
    assert wf_out.dtype == torch.bfloat16
    assert torch.isfinite(wf_out).all()
    torch.testing.assert_close(wf_out.float(), base_out.float() * 2.0, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not HAS_MPS, reason="Requires Apple Silicon MPS")
@pytest.mark.parametrize("convrot", [False, True])
def test_mps_int8_tensorwise_linear_full_precision_false(monkeypatch, convrot):
    from backend.quant_ops import TensorWiseINT8Layout

    mps = torch.device("mps")
    ops = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[])
    w = torch.randn(128, 256, dtype=torch.bfloat16)
    qd, params = TensorWiseINT8Layout.quantize(w, is_weight=True, per_channel=True, convrot=convrot, convrot_groupsize=256)
    conf = {"format": "int8_tensorwise"}
    if convrot:
        conf["convrot"] = True
        conf["convrot_groupsize"] = 256
    sd_base = {
        "weight": qd,
        "weight_scale": params.scale.float(),
        "bias": torch.zeros(128, dtype=torch.bfloat16),
        "comfy_quant": torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8),
    }

    x = torch.randn(1, 8, 256, device=mps, dtype=torch.bfloat16)

    # 1. Direct device="mps" load with full_precision_mm=False, disabled=[]
    layer_mps = ops.Linear(256, 128, bias=True, device=mps, dtype=torch.bfloat16)
    layer_mps.load_state_dict({k: v.clone() for k, v in sd_base.items()})
    assert omp._mps_unsupported_quant(layer_mps.weight, mps) is True

    with torch.inference_mode():
        out_mps = layer_mps(x)
    assert out_mps.device.type == "mps" and torch.isfinite(out_mps).all()

    # 2. CPU load -> .to("mps")
    layer_cpu = ops.Linear(256, 128, bias=True, device="cpu", dtype=torch.bfloat16)
    layer_cpu.load_state_dict({k: v.clone() for k, v in sd_base.items()})
    layer_cpu.to(mps)
    with torch.inference_mode():
        out_moved = layer_cpu(x)
    assert out_moved.device.type == "mps" and torch.isfinite(out_moved).all()

    # 3. Uncached path (REMI_MPS_DEQUANT_CACHE_MB=0) exercises _convrot_linear / _dequantize_quantized_weight directly
    monkeypatch.setenv("REMI_MPS_DEQUANT_CACHE_MB", "0")
    with torch.inference_mode():
        out_uncached = layer_mps(x)
    assert out_uncached.device.type == "mps" and torch.isfinite(out_uncached).all()

    # 4. With weight_function (LoRA) attached
    layer_mps.weight_function = [lambda wt: wt * 1.0]
    with torch.inference_mode():
        out_wf = layer_mps(x)
    assert out_wf.device.type == "mps" and torch.isfinite(out_wf).all()


# ---------------------------------------------------------------------------
# MPS CPU-offload (lowvram / parameters_manual_cast=True) Linear
# ---------------------------------------------------------------------------


def _make_cpu_offload_quant_linear_sd(fmt: str, weight: torch.Tensor, *, convrot: bool = False) -> dict[str, torch.Tensor]:
    from backend.quant_ops import (
        AsymW4A8Int8Layout,
        TensorCoreFP8E5M2Layout,
        TensorWiseINT8Layout,
    )

    bias = torch.zeros(weight.shape[0], dtype=weight.dtype)
    if fmt == "float8_e4m3fn":
        qd, params = TensorCoreFP8E4M3Layout.quantize(weight, scale="recalculate")
        return {"weight": qd, "weight_scale": params.scale, "bias": bias, "comfy_quant": torch.tensor(list(json.dumps({"format": fmt}).encode()), dtype=torch.uint8)}
    if fmt == "float8_e5m2":
        qd, params = TensorCoreFP8E5M2Layout.quantize(weight, scale="recalculate")
        return {"weight": qd, "weight_scale": params.scale, "bias": bias, "comfy_quant": torch.tensor(list(json.dumps({"format": fmt}).encode()), dtype=torch.uint8)}
    if fmt == "nvfp4":
        qd, params = TensorCoreNVFP4Layout_.quantize(weight, scale="recalculate")
        return {"weight": qd, "weight_scale_2": params.scale, "weight_scale": params.block_scale, "bias": bias, "comfy_quant": torch.tensor(list(json.dumps({"format": fmt}).encode()), dtype=torch.uint8)}
    if fmt == "mxfp8":
        qd, params = TensorCoreMXFP8Layout_.quantize(weight, scale="recalculate")
        return {"weight": qd, "weight_scale": params.scale, "bias": bias, "comfy_quant": torch.tensor(list(json.dumps({"format": fmt}).encode()), dtype=torch.uint8)}
    if fmt == "int8_tensorwise":
        qd, params = TensorWiseINT8Layout.quantize(weight, is_weight=True, per_channel=True, convrot=convrot, convrot_groupsize=256)
        conf = {"format": fmt}
        if convrot:
            conf.update({"convrot": True, "convrot_groupsize": 256})
        return {"weight": qd, "weight_scale": params.scale.float(), "bias": bias, "comfy_quant": torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)}
    if fmt == "asym_w4a8_int8":
        qd, params = AsymW4A8Int8Layout.quantize(weight, group_size=16, convrot_groupsize=256)
        sd = {
            "weight": qd,
            "weight_s_rel": params.scale,
            "weight_s_channel": params.s_channel,
            "bias": bias,
            "comfy_quant": torch.tensor(list(json.dumps({"format": fmt, "group_size": 16, "convrot_groupsize": 256}).encode()), dtype=torch.uint8),
        }
        if params.codebook is not None:
            sd["weight_codebook"] = params.codebook
        return sd
    raise ValueError(fmt)


@pytest.mark.skipif(not HAS_MPS, reason="Requires Apple Silicon MPS")
@pytest.mark.parametrize(
    ("fmt", "convrot"),
    [
        ("float8_e4m3fn", False),
        ("float8_e5m2", False),
        ("nvfp4", False),
        ("mxfp8", False),
        ("int8_tensorwise", False),
        ("int8_tensorwise", True),
        ("asym_w4a8_int8", False),
    ],
)
def test_mps_cpu_offload_lowvram_linear_quantized_no_cache_device_mismatch(monkeypatch, fmt, convrot):
    mps = torch.device("mps")
    omp.clear_mps_dequant_cache()
    monkeypatch.setenv("REMI_MPS_DEQUANT_CACHE_MB", "64")

    gen = torch.Generator().manual_seed(7)
    w = (torch.randn(128, 256, generator=gen) * 0.05).to(torch.bfloat16)
    sd = _make_cpu_offload_quant_linear_sd(fmt, w, convrot=convrot)

    ops = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[])
    layer = ops.Linear(256, 128, bias=True, device="cpu", dtype=torch.bfloat16)
    layer.parameters_manual_cast = True
    layer.load_state_dict({k: v.clone() for k, v in sd.items()})
    assert isinstance(layer.weight, omp.QuantizedTensor)
    assert layer.weight.device.type == "cpu"

    x_cpu = torch.randn(1, 8, 256, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    x_mps = x_cpu.to(mps)

    entries_before = omp.mps_dequant_cache_stats()["entries"]
    with torch.inference_mode():
        ref = torch.nn.functional.linear(
            x_cpu,
            layer.weight.dequantize().to(dtype=x_cpu.dtype),
            layer.bias.to(dtype=x_cpu.dtype),
        )
        out = layer(x_mps)
    entries_after = omp.mps_dequant_cache_stats()["entries"]

    assert out.device.type == "mps"
    assert out.dtype == torch.bfloat16
    assert out.shape == (1, 8, 128)
    assert torch.isfinite(out).all()
    assert entries_after == entries_before
    torch.testing.assert_close(out.cpu().float(), ref.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not HAS_MPS, reason="Requires Apple Silicon MPS")
@pytest.mark.parametrize(("fmt", "convrot"), [("float8_e4m3fn", False), ("int8_tensorwise", True)])
def test_mps_cpu_offload_lowvram_linear_full_precision_zero_cache_and_lora(monkeypatch, fmt, convrot):
    mps = torch.device("mps")
    omp.clear_mps_dequant_cache()
    gen = torch.Generator().manual_seed(11)
    w = (torch.randn(128, 256, generator=gen) * 0.05).to(torch.bfloat16)
    sd = _make_cpu_offload_quant_linear_sd(fmt, w, convrot=convrot)

    x_small = torch.randn(1, 8, 256, device=mps, dtype=torch.bfloat16)
    x_large = torch.randn(1, 128, 256, device=mps, dtype=torch.bfloat16)

    for full_precision_mm in (True, False):
        for cache_mb in ("64", "0"):
            monkeypatch.setenv("REMI_MPS_DEQUANT_CACHE_MB", cache_mb)
            ops = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=full_precision_mm, disabled=[])
            layer = ops.Linear(256, 128, bias=True, device="cpu", dtype=torch.bfloat16)
            layer.parameters_manual_cast = True
            layer.load_state_dict({k: v.clone() for k, v in sd.items()})
            assert layer.weight.device.type == "cpu"

            entries_before = omp.mps_dequant_cache_stats()["entries"]
            assert omp._mps_dequant_cache.get_or_dequantize(layer, layer.weight, torch.bfloat16) is None
            with torch.inference_mode():
                out_small = layer(x_small)
                out_large = layer(x_large)
            assert out_small.device.type == "mps" and torch.isfinite(out_small).all()
            assert out_large.device.type == "mps" and torch.isfinite(out_large).all()
            assert omp.mps_dequant_cache_stats()["entries"] == entries_before

            # Attached weight_function (LoRA) with CPU-resident weight & MPS input
            layer.weight_function = [lambda wt: wt * 1.0]
            with torch.inference_mode():
                out_wf = layer(x_small)
            assert out_wf.device.type == "mps" and torch.isfinite(out_wf).all()
            assert omp.mps_dequant_cache_stats()["entries"] == entries_before
    omp.clear_mps_dequant_cache()


# ---------------------------------------------------------------------------
# Neo-decoupled runtime fixes: sd_vae CPU offload & loaded_vae_file + kdiffusion zero-denoise
# ---------------------------------------------------------------------------


def test_sd_vae_store_reload_restore_cpu_offload_and_double_override_safety(monkeypatch, tmp_path):
    from remi.testing import webui_state

    with webui_state():
        from modules import sd_vae, shared

        dev = torch.device("mps") if HAS_MPS else torch.device("cpu")
        vae_mod = torch.nn.Linear(4, 4, bias=True).to(device=dev, dtype=torch.float32)
        orig_weight = vae_mod.weight.detach().cpu().clone()
        ckpt_info = SimpleNamespace(filename="base.safetensors")
        fake_model = SimpleNamespace(first_stage_model=vae_mod, sd_checkpoint_info=ckpt_info)

        monkeypatch.setattr(shared, "sd_model", fake_model)
        monkeypatch.setattr(sd_vae, "base_vae", None)
        monkeypatch.setattr(sd_vae, "loaded_vae_file", None)
        monkeypatch.setattr(sd_vae, "checkpoint_info", None)

        vae_path_1 = tmp_path / "custom_a.safetensors"
        vae_path_2 = tmp_path / "custom_b.safetensors"
        vae_path_1.write_bytes(b"vae-a")
        vae_path_2.write_bytes(b"vae-b")

        override_1 = {
            "weight": torch.full((4, 4), 2.5, dtype=torch.float32),
            "bias": torch.zeros(4, dtype=torch.float32),
            "loss.unused": torch.ones(1),
        }
        override_2 = {
            "weight": torch.full((4, 4), -3.0, dtype=torch.float32),
            "bias": torch.ones(4, dtype=torch.float32),
        }
        sd_by_path = {str(vae_path_1): override_1, str(vae_path_2): override_2}
        monkeypatch.setattr(sd_vae.utils, "load_torch_file", lambda p: sd_by_path[str(p)])

        try:
            assert sd_vae.reload_vae_weights(str(vae_path_1)) is True
            assert sd_vae.get_loaded_vae_name() == "custom_a.safetensors"
            assert sd_vae.base_vae is not None
            # Stored base_vae tensors are cloned onto CPU rather than retained on GPU/MPS
            assert all(t.device.type == "cpu" for t in sd_vae.base_vae.values() if isinstance(t, torch.Tensor))
            torch.testing.assert_close(vae_mod.weight.detach().cpu(), override_1["weight"])

            # A second override before restore must NOT overwrite base_vae with override_1
            assert sd_vae.reload_vae_weights(str(vae_path_2)) is True
            assert sd_vae.get_loaded_vae_name() == "custom_b.safetensors"
            torch.testing.assert_close(vae_mod.weight.detach().cpu(), override_2["weight"])
            torch.testing.assert_close(sd_vae.base_vae["weight"], orig_weight)

            # Restoring puts original base weights back on the model's device and clears loaded_vae_file
            sd_vae.restore_vae_weights()
            assert sd_vae.loaded_vae_file is None
            assert sd_vae.get_loaded_vae_name() is None
            assert sd_vae.base_vae is None
            assert vae_mod.weight.device.type == dev.type
            torch.testing.assert_close(vae_mod.weight.detach().cpu(), orig_weight)
        finally:
            sd_vae.delete_base_vae()
            sd_vae.loaded_vae_file = None


def test_kdiffusion_sample_img2img_zero_denoise_and_short_sigma_sched(monkeypatch):
    from remi.testing import webui_state

    with webui_state():
        from modules import sd_samplers_kdiffusion, shared

        monkeypatch.setattr(sd_samplers_kdiffusion, "sampling_prepare", lambda unet, x: None)

        called = []

        def fake_func(model, x, sigmas, extra_args=None, **kwargs):
            called.append((x, sigmas))
            return x + 1.0

        sampler = object.__new__(sd_samplers_kdiffusion.KDiffusionSampler)
        sampler.func = fake_func
        sampler.config = SimpleNamespace(options={"discard_next_to_last_sigma": True})
        sampler.model_wrap = SimpleNamespace(
            inner_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=object())),
            predictor=SimpleNamespace(noise_scaling=lambda sigma, noise, x, max_denoise=False: x + noise),
        )
        sampler.get_sigmas = lambda p, n: torch.tensor([0.0], dtype=torch.float32)
        sampler.initialize = lambda p: {}

        x = torch.randn(1, 4, 8, 8)
        noise = torch.randn_like(x)

        # 1. denoising_strength == 0.0 returns x untouched without calling self.func
        p_zero = SimpleNamespace(denoising_strength=0.0, steps=20, extra_generation_params={})
        out_zero = sampler.sample_img2img(p_zero, x, noise, None, None)
        assert torch.equal(out_zero, x)
        assert called == []

        # 2. Short 1-element sigma_sched (e.g. discard_next_to_last_sigma at 1 step) returns x instead of IndexError on sigma_sched[-2]
        def fake_sigma_min_func(model, x, sigma_min, sigma_max, n, **kwargs):
            called.append((sigma_min, sigma_max, n))
            return x + 1.0

        sampler.func = fake_sigma_min_func
        monkeypatch.setattr(shared.opts, "img2img_fix_steps", False, raising=False)
        p_short = SimpleNamespace(denoising_strength=0.5, steps=1, extra_generation_params={})
        out_short = sampler.sample_img2img(p_short, x, noise, None, None)
        assert torch.equal(out_short, x)
        assert called == []


def test_load_state_dict_ignore_start_string_does_not_split_into_chars(capsys):
    from backend.state_dict import encode_comfy_quant, load_state_dict

    model = torch.nn.Module()
    model.add_module("layers", torch.nn.Linear(2, 2, bias=False))
    model.add_module("lm_head", torch.nn.Linear(2, 2, bias=False))

    # Passing ignore_start="lm_head." must only suppress keys starting with "lm_head.",
    # NOT split the string into ('l','m','_','h','e','a','d','.') and hide "layers.weight".
    load_state_dict(model, {}, log_name="TestModel", ignore_start="lm_head.")
    out = capsys.readouterr().out
    assert "layers.weight" in out
    assert "lm_head.weight" not in out

    # Verify encode_comfy_quant round-trips JSON identically as uint8 tensor
    encoded = encode_comfy_quant({"format": "float8_e4m3fn"})
    assert encoded.dtype == torch.uint8
    assert json.loads(encoded.numpy().tobytes()) == {"format": "float8_e4m3fn"}


def test_string_to_seed_matches_reference_crc32_for_ascii_bytes_and_unicode():
    from backend.patcher.lora import string_to_seed

    def _ref(data):
        crc = 0xFFFFFFFF
        for byte in data:
            if isinstance(byte, str):
                byte = ord(byte)
            crc ^= byte
            for _ in range(8):
                crc = ((crc >> 1) ^ 0xEDB88320) if (crc & 1) else (crc >> 1)
        return crc ^ 0xFFFFFFFF

    for sample in ("", "diffusion_model.blocks.0.attn.to_q.weight", b"raw-bytes\x00\xff", "日本語_key"):
        assert string_to_seed(sample) == _ref(sample)


def test_model_patcher_add_patches_avoids_state_dict_on_nn_module():
    from backend.patcher.base import ModelPatcher

    class _GuardedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, bias=False)

        def state_dict(self, *args, **kwargs):
            raise AssertionError("add_patches must not serialize state_dict() on nn.Module")

    patcher = ModelPatcher(_GuardedModel(), torch.device("cpu"), torch.device("cpu"))
    added = patcher.add_patches({"linear.weight": ("diff", (torch.zeros(4, 4),)), "missing.weight": ("diff", (torch.zeros(4, 4),))})
    assert added == ["linear.weight"]


def test_cfg_denoiser_short_circuits_s_min_uncond_zero_without_sigma_sync(monkeypatch):
    from modules import prompt_parser, sd_samplers_cfg_denoiser, sd_samplers_common

    class _NoCompareScalar:
        def __gt__(self, _other):
            raise AssertionError("sigma[0] compared even though s_min_uncond == 0")

        def __lt__(self, _other):
            raise AssertionError("sigma[0] compared even though s_min_uncond == 0")

    class _FakeSigma:
        def __getitem__(self, idx):
            return _NoCompareScalar()

    denoiser = sd_samplers_cfg_denoiser.CFGDenoiser(SimpleNamespace(sampler_extra_args={}))
    denoiser.step = 1
    denoiser.total_steps = 10
    denoiser.p = SimpleNamespace(is_hr_pass=False, refiner_cfg=None, extra_generation_params={}, scripts=None)

    monkeypatch.setattr(sd_samplers_cfg_denoiser, "state", SimpleNamespace(interrupted=False, skipped=False, sampling_step=1, sampling_steps=10))
    monkeypatch.setattr(sd_samplers_cfg_denoiser, "opts", SimpleNamespace(skip_early_cond=0.0, s_min_uncond_all=False))
    monkeypatch.setattr(sd_samplers_common, "apply_refiner", lambda *a, **kw: False)
    monkeypatch.setattr(sd_samplers_common, "store_latent", lambda *a, **kw: None)
    monkeypatch.setattr(prompt_parser, "reconstruct_multicond_batch", lambda c, s: ([], c))
    monkeypatch.setattr(prompt_parser, "reconstruct_cond_batch", lambda u, s: u)
    monkeypatch.setattr(sd_samplers_cfg_denoiser, "cfg_denoiser_callback", lambda *a, **kw: None)
    monkeypatch.setattr(sd_samplers_cfg_denoiser, "cfg_after_cfg_callback", lambda *a, **kw: None)
    monkeypatch.setattr(sd_samplers_cfg_denoiser, "sampling_function", lambda *a, **kw: (torch.zeros(1, 4, 2, 2), None, None))

    out = denoiser.forward(torch.zeros(1, 4, 2, 2), _FakeSigma(), None, None, 7.0, 0.0, None)
    assert out.shape == (1, 4, 2, 2)


def test_torch_chunk_gated_delta_rule_solve_triangular_matches_reference_loop():
    from backend.nn.llm.llama import torch_chunk_gated_delta_rule

    gen = torch.Generator().manual_seed(42)
    q = torch.randn(1, 70, 2, 16, generator=gen, dtype=torch.float32)
    k = torch.randn(1, 70, 2, 16, generator=gen, dtype=torch.float32)
    v = torch.randn(1, 70, 2, 16, generator=gen, dtype=torch.float32)
    g = -torch.rand(1, 70, 2, generator=gen, dtype=torch.float32) * 0.2
    beta = torch.rand(1, 70, 2, generator=gen, dtype=torch.float32) * 0.5

    out, state = torch_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64, output_final_state=True)

    # Reference implementation using the original 63-step sequential recurrence
    qf = torch.nn.functional.normalize(q, dim=-1).transpose(1, 2).contiguous()
    kf = torch.nn.functional.normalize(k, dim=-1).transpose(1, 2).contiguous()
    vf = v.transpose(1, 2).contiguous()
    bf = beta.transpose(1, 2).contiguous()
    gf = g.transpose(1, 2).contiguous()
    pad = (64 - 70 % 64) % 64
    qf, kf, vf = [torch.nn.functional.pad(t, (0, 0, 0, pad)) for t in (qf, kf, vf)]
    bf, gf = torch.nn.functional.pad(bf, (0, pad)), torch.nn.functional.pad(gf, (0, pad))
    qf = qf * (1 / (qf.shape[-1] ** 0.5))
    vb, kb = vf * bf.unsqueeze(-1), kf * bf.unsqueeze(-1)
    qf, kf, vf, kb, vb = [t.reshape(1, 2, -1, 64, t.shape[-1]) for t in (qf, kf, vf, kb, vb)]
    gf = gf.reshape(1, 2, -1, 64).cumsum(dim=-1)
    mask0 = torch.triu(torch.ones(64, 64, dtype=torch.bool), diagonal=0)
    decay = ((gf.unsqueeze(-1) - gf.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((kb @ kf.transpose(-1, -2)) * decay).masked_fill(mask0, 0)
    for i in range(1, 64):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(64)
    val = attn @ vb
    k_cum = attn @ (kb * gf.exp().unsqueeze(-1))
    ref_state = torch.zeros(1, 2, 16, 16)
    ref_out = torch.zeros_like(val)
    mask1 = torch.triu(torch.ones(64, 64, dtype=torch.bool), diagonal=1)
    for i in range(val.shape[2]):
        qi, ki, vi = qf[:, :, i], kf[:, :, i], val[:, :, i]
        a = (qi @ ki.transpose(-1, -2) * decay[:, :, i]).masked_fill_(mask1, 0)
        vn = vi - k_cum[:, :, i] @ ref_state
        ref_out[:, :, i] = (qi * gf[:, :, i, :, None].exp()) @ ref_state + a @ vn
        ref_state = ref_state * gf[:, :, i, -1, None, None].exp() + (ki * (gf[:, :, i, -1, None] - gf[:, :, i]).exp()[..., None]).transpose(-1, -2) @ vn
    ref_out = ref_out.reshape(1, 2, -1, 16)[:, :, :70].transpose(1, 2).contiguous()

    torch.testing.assert_close(out, ref_out, atol=0.0, rtol=0.0)
    torch.testing.assert_close(state, ref_state, atol=0.0, rtol=0.0)


def test_tiled_scale_multidim_feather_preserves_baseline_output():
    from backend.patcher.vae import tiled_scale_multidim

    gen = torch.Generator().manual_seed(9)
    samples = torch.randn(1, 4, 24, 24, generator=gen)
    out = tiled_scale_multidim(samples, lambda s: s.repeat(1, 1, 2, 2)[:, :3, : s.shape[2] * 2, : s.shape[3] * 2], tile=(16, 16), overlap=6, upscale_amount=2, out_channels=3)
    assert out.shape == (1, 3, 48, 48)
    assert torch.isfinite(out).all()


def test_fp8_unit_scale_avoids_inference_and_compile_cache_poisoning(monkeypatch):
    from backend import operations

    dev = torch.device("cpu")
    operations._FP8_UNIT_SCALE.pop(dev, None)
    with torch.inference_mode():
        scale = operations._fp8_unit_scale(dev)
    assert not scale.is_inference()
    assert operations._FP8_UNIT_SCALE.get(dev) is scale

    # Under torch.compiler.is_compiling(), returns a fresh tensor without mutating cache
    operations._FP8_UNIT_SCALE.pop(dev, None)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    compiling_scale = operations._fp8_unit_scale(dev)
    assert compiling_scale.item() == 1.0
    assert dev not in operations._FP8_UNIT_SCALE


def test_model_patcher_add_patches_preserves_tied_parameter_aliases():
    from backend.patcher.base import ModelPatcher

    class TiedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = torch.nn.Linear(4, 4, bias=False)
            self.alias = self.shared

    m = TiedModel()
    patcher = ModelPatcher(m, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    added = patcher.add_patches(
        {
            "shared.weight": ("diff", (torch.zeros(4, 4),)),
            "alias.weight": ("diff", (torch.zeros(4, 4),)),
        },
        strength_patch=1.0,
    )
    assert set(added) == {"shared.weight", "alias.weight"}


def test_to_bool_handles_numeric_reals():
    from modules.anima_support import to_bool

    assert to_bool(1.0) is True
    assert to_bool(2) is True
    assert to_bool(0.0) is False
    assert to_bool(float("nan"), fallback=True) is True
    assert to_bool(float("inf"), fallback=False) is False


def test_safe_torch_load_blocks_rce_and_preserves_global_safe_globals(tmp_path):
    import argparse
    import importlib.util
    import pickle

    import numpy as np

    import backend.utils  # noqa: F401 - registers process-wide np.dtype safe global

    spec = importlib.util.spec_from_file_location(
        "annotator_util_safe_load_test",
        ROOT / "extensions-builtin" / "forge_legacy_preprocessors" / "annotator" / "util.py",
    )
    assert spec is not None and spec.loader is not None
    util = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(util)

    assert np.dtype in torch.serialization.get_safe_globals()

    # Missing file propagates FileNotFoundError without entering fallback or stripping safe globals
    with pytest.raises(FileNotFoundError):
        util.safe_torch_load(str(tmp_path / "missing.pth"))
    assert np.dtype in torch.serialization.get_safe_globals()

    # Benign checkpoint with argparse.Namespace + NumPy scalar loads via fallback and preserves np.dtype
    benign = tmp_path / "benign.pth"
    torch.save({"meta": argparse.Namespace(step=1), "val": np.float32(1.5), "w": torch.ones(2)}, benign)
    loaded = util.safe_torch_load(str(benign))
    assert loaded["meta"].step == 1
    assert float(loaded["val"]) == pytest.approx(1.5)
    assert np.dtype in torch.serialization.get_safe_globals()

    # Crafted protocol-2 pickle RCE payload is blocked and safe globals stay intact
    class _Evil:
        def __reduce__(self):
            return (eval, ("1+1",))

    evil = tmp_path / "evil.pth"
    torch.save({"evil": _Evil()}, evil)
    with pytest.raises(pickle.UnpicklingError):
        util.safe_torch_load(str(evil))
    assert np.dtype in torch.serialization.get_safe_globals()


def test_loader_single_file_diffusers_reads_disk_once(tmp_path, monkeypatch):
    import huggingface_guess

    from backend import loader

    ckpt = tmp_path / "diffusers_single.safetensors"
    ckpt.write_bytes(b"stub")
    reads = 0

    def fake_load(path, return_metadata=False):
        nonlocal reads
        reads += 1
        return {"raw_diffusers_key": torch.zeros(1)}, {"src": "test"}

    calls = 0

    def fake_guess(sd):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ModuleNotFoundError("Failed to recognize model...")
        assert "model.diffusion_model.converted_key" in sd
        return SimpleNamespace(huggingface_repo="test/repo")

    monkeypatch.setattr(loader, "load_torch_file", fake_load)
    monkeypatch.setattr(loader, "refuse_unsupported_layouts", lambda *a, **k: None)
    monkeypatch.setattr(loader, "convert_quantization", lambda sd, meta: (sd, meta))
    monkeypatch.setattr(loader, "convert_diffusers_mmdit", lambda sd, prefix: {"converted_key": sd["raw_diffusers_key"]})
    monkeypatch.setattr(huggingface_guess, "guess", fake_guess)

    sd, meta, guess = loader._load_single_file(ckpt)
    assert reads == 1
    assert calls == 2
    assert meta == {"src": "test"}
    assert "model.diffusion_model.converted_key" in sd
    assert guess.huggingface_repo == "test/repo"


def test_sd_models_prefix_boundary_symlink_cycle_and_header_cap(tmp_path, monkeypatch):
    from remi.testing import webui_state

    with webui_state():
        from modules import sd_models, shared

        monkeypatch.setattr(shared.opts, "list_hidden_files", True, raising=False)
        monkeypatch.setattr(sd_models, "checkpoints_list", {})
        monkeypatch.setattr(sd_models, "checkpoint_aliases", {})

        base_dir = tmp_path / "Stable-diffusion"
        sibling_dir = tmp_path / "Stable-diffusion-extra"
        base_dir.mkdir()
        sibling_dir.mkdir()
        ckpt_a = base_dir / "a.safetensors"
        ckpt_b = sibling_dir / "b.safetensors"
        ckpt_a.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
        ckpt_b.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
        loop = base_dir / "loop"
        loop.symlink_to(base_dir, target_is_directory=True)

        monkeypatch.setattr(sd_models, "model_path", str(base_dir))
        monkeypatch.setattr(sd_models.cmd_opts, "ckpt_dirs", [str(sibling_dir)], raising=False)
        monkeypatch.setattr(sd_models.cache, "cached_data_for_file", lambda _s, _t, _f, fn: fn())
        monkeypatch.setattr(sd_models.hashes, "sha256_from_cache", lambda *_a, **_k: None)
        monkeypatch.setattr("backend.nn.dit_registry.diffusers_checkpoint_info", lambda _p: (None, None))

        sd_models.list_models()
        names = {info.name for info in sd_models.checkpoints_list.values()}
        assert "a.safetensors" in names
        assert "b.safetensors" in names
        assert not any(n.startswith("-extra") for n in names)

        oversized = tmp_path / "huge.safetensors"
        oversized.write_bytes((128 * 1024 * 1024).to_bytes(8, "little") + b'{"a":1}')
        with pytest.raises(AssertionError, match="not a safetensors file"):
            sd_models.read_metadata_from_safetensors(str(oversized))


def test_controlnet_patcher_cleanup_and_chroma_empty_clip_target():
    from huggingface_guess import model_list

    from backend.patcher.controlnet import ControlLora, T2IAdapter
    from backend.text_processing.textual_inversion import EmbeddingDatabase

    lora = ControlLora({})
    lora.cleanup()
    assert lora.control_model is None

    adapter = T2IAdapter(SimpleNamespace(unshuffle_amount=8, xl=False), channels_in=3)
    adapter.control_input = [torch.zeros(1)]
    adapter.cleanup()
    assert adapter.control_input is None

    assert model_list.Chroma({}).clip_target({}) == {}

    db = EmbeddingDatabase()
    db.tokenizer = lambda names, **kw: {"input_ids": [[]]}
    assert db.register_embedding_by_name(SimpleNamespace(name="empty"), "empty") is None


def test_model_capabilities_detects_turbo_and_distilled_engines():
    from backend.nn.model_capabilities import capability_summary_for_preset

    for preset, attrs in (
        ("fibo", {"is_fibo_turbo": True}),
        ("zit", {"is_zimage_turbo": True}),
        ("qwen21", {"is_qwen21_engine": True, "use_dynamic_shifting": False}),
    ):
        summary = capability_summary_for_preset(preset, sd_model=SimpleNamespace(**attrs), checkpoint="custom_name.safetensors")
        assert "Turbo" in summary["badges"], (preset, summary["badges"])


def test_model_patcher_clone_gc_preserves_parent_pins_and_loaded_model_is_dead(monkeypatch):
    from backend.patcher.base import ModelPatcher

    net = torch.nn.Linear(4, 4, bias=False)
    unpinned: list[str] = []
    detached: list[bool] = []
    patcher = ModelPatcher(net, load_device=torch.device("cpu"), offload_device=torch.device("cpu"), size=64)
    patcher.pinned.add("weight")
    monkeypatch.setattr(ModelPatcher, "unpin_all_weights", lambda self: unpinned.append("unpin"))
    monkeypatch.setattr(ModelPatcher, "detach", lambda self, unpatch_all=True: detached.append(unpatch_all))

    clone = patcher.clone()
    assert clone.parent is patcher
    del clone
    gc.collect()
    assert unpinned == [] and detached == [] and "weight" in patcher.pinned

    # LoadedModel.is_dead() does not crash after model_unload() sets real_model = None
    lm = memory_management.LoadedModel(patcher)
    lm.real_model = None
    assert lm.is_dead() is False


def test_load_models_gpu_skips_detach_bounce_for_already_loaded_patcher(monkeypatch):
    from backend.patcher.base import ModelPatcher

    net = torch.nn.Linear(4, 4, bias=False)
    patcher = ModelPatcher(net, load_device=torch.device("cpu"), offload_device=torch.device("cpu"), size=64)
    detach_calls: list[bool] = []
    orig_detach = patcher.detach
    monkeypatch.setattr(patcher, "detach", lambda unpatch_all=True: (detach_calls.append(unpatch_all), orig_detach(unpatch_all=unpatch_all))[1])

    orig_loaded = list(memory_management.current_loaded_models)
    try:
        memory_management.current_loaded_models.clear()
        memory_management.load_models_gpu([patcher])
        detach_calls.clear()
        memory_management.load_models_gpu([patcher])
        assert detach_calls == []
    finally:
        memory_management.current_loaded_models[:] = orig_loaded


def test_wan_vae_encode_and_encode_tiled_handle_4d_and_5d_inputs(monkeypatch):
    from backend.patcher.vae import VAE

    seen_shapes: list[tuple[int, ...]] = []

    class _FakeWanModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(z_dim=16)
            self.decoder = SimpleNamespace(head=[SimpleNamespace(out_channels=3)])
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            seen_shapes.append(tuple(x.shape))
            b, _c, t, h, w = x.shape
            t_out = max(1, (t + 3) // 4)
            return torch.full((b, 16, t_out, h // 8, w // 8), float(t), dtype=torch.float32)

    monkeypatch.setattr(memory_management, "load_models_gpu", lambda *a, **kw: None)
    monkeypatch.setattr(memory_management, "get_free_memory", lambda *_a, **_kw: 8 * 1024**3)
    monkeypatch.setattr(memory_management, "vae_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(memory_management, "vae_offload_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(memory_management, "intermediate_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(memory_management, "VAE_ALWAYS_TILED", False)

    vae = VAE(model=_FakeWanModel(), device=torch.device("cpu"), dtype=torch.float32, is_wan=True)

    # 4D single image [1, H, W, C] and 4D multi-frame video [T=5, H, W, C] -> [1, 3, T, H, W]
    for frames in (1, 5):
        seen_shapes.clear()
        inp = torch.rand(frames, 16, 16, 3)
        out_direct = vae.encode(inp)
        out_tiled = vae.encode_tiled(inp, tile_x=16, tile_y=16, overlap=8)
        assert seen_shapes == [(1, 3, frames, 16, 16), (1, 3, frames, 16, 16)]
        assert out_direct.shape == out_tiled.shape == (1, 16, (frames + 3) // 4, 2, 2)
        torch.testing.assert_close(out_direct, out_tiled, atol=0.0, rtol=0.0)

    # 5D batched video [B=2, T=5, H, W, C] -> [2, 3, 5, H, W] (previously crashed with 6D in encode_tiled)
    seen_shapes.clear()
    inp_5d = torch.rand(2, 5, 16, 16, 3)
    out_5d_direct = vae.encode(inp_5d)
    out_5d_tiled = vae.encode_tiled(inp_5d, tile_x=16, tile_y=16, overlap=8)
    assert out_5d_direct.shape == out_5d_tiled.shape == (2, 16, 2, 2, 2)
    assert seen_shapes[0] == (2, 3, 5, 16, 16)
    assert seen_shapes[1:] == [(1, 3, 5, 16, 16), (1, 3, 5, 16, 16)]
    torch.testing.assert_close(out_5d_direct, out_5d_tiled, atol=0.0, rtol=0.0)


def test_shared_quantization_serialization_and_mixed_precision_roundtrip(tmp_path):
    import json

    from safetensors.torch import load_file, save_file

    from backend import operations_mixed_precision as omp
    from backend.state_dict import encode_comfy_quant

    conf = {"format": "float8_e4m3fn", "full_precision_matrix_mult": False}
    encoded = encode_comfy_quant(conf)
    expected = torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)
    assert encoded.dtype == torch.uint8 and encoded.is_contiguous()
    assert torch.equal(encoded, expected)

    sf_path = tmp_path / "quant.safetensors"
    save_file({"layer.comfy_quant": encoded}, str(sf_path))
    assert torch.equal(load_file(str(sf_path))["layer.comfy_quant"], expected)

    ops = omp.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=True, disabled=[])
    for fmt, qdata, scale, extra_conf in (
        ("float8_e4m3fn", torch.randn(4, 8).to(torch.float8_e4m3fn), torch.tensor(0.25, dtype=torch.float32), {}),
        ("float8_e4m3fn_rowwise", torch.randn(4, 8).to(torch.float8_e4m3fn), torch.full((4, 1), 0.5, dtype=torch.float32), {}),
        ("int8_tensorwise", torch.randint(-100, 100, (4, 8), dtype=torch.int8), torch.tensor(0.125, dtype=torch.float32), {"convrot": True, "convrot_groupsize": 4}),
    ):
        src = ops.Linear(8, 4, bias=True, device="cpu", dtype=torch.bfloat16)
        raw_sd = {
            "weight": qdata.clone(),
            "weight_scale": scale.clone(),
            "bias": torch.zeros(4, dtype=torch.bfloat16),
            "comfy_quant": encode_comfy_quant({"format": fmt, **extra_conf}),
        }
        src.load_state_dict(raw_sd, strict=True)
        dumped = src.state_dict()
        assert json.loads(dumped["comfy_quant"].numpy().tobytes())["format"] == fmt

        dst = ops.Linear(8, 4, bias=True, device="cpu", dtype=torch.bfloat16)
        dst.load_state_dict(dict(dumped), strict=True)
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        with torch.inference_mode():
            torch.testing.assert_close(src(x), dst(x), atol=0.0, rtol=0.0)

    emb_src = ops.Embedding(6, 4)
    emb_sd = {
        "weight": torch.randint(-64, 64, (6, 4), dtype=torch.int8),
        "weight_scale": torch.tensor(0.25, dtype=torch.float32),
        "comfy_quant": encode_comfy_quant({"format": "int8_tensorwise"}),
    }
    emb_src.load_state_dict(emb_sd, strict=True)
    emb_dumped = emb_src.state_dict()
    emb_dst = ops.Embedding(6, 4)
    emb_dst.load_state_dict(dict(emb_dumped), strict=True)
    idx = torch.tensor([0, 3, 5], dtype=torch.long)
    with torch.inference_mode():
        torch.testing.assert_close(emb_src(idx), emb_dst(idx), atol=0.0, rtol=0.0)


def test_model_patch_lifecycle_clone_swap_repatch_and_parent_gc(monkeypatch):
    from backend.patcher.base import ModelPatcher

    net = torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.ones_(net.weight)
    parent = ModelPatcher(net, load_device=torch.device("cpu"), offload_device=torch.device("cpu"), size=64)

    orig_loaded = list(memory_management.current_loaded_models)
    try:
        memory_management.current_loaded_models.clear()
        # 1. Re-calling load_models_gpu on an already-loaded patcher after add_patches still applies the new patch.
        memory_management.load_models_gpu([parent])
        delta = torch.full((4, 4), 2.0)
        parent.add_patches({"weight": ("diff", (delta,))}, strength_patch=1.0)
        memory_management.load_models_gpu([parent])
        torch.testing.assert_close(net.weight.detach(), torch.full((4, 4), 3.0))

        # 2. Swapping from a loaded clone back to parent still detaches the superseded clone.
        clone = parent.clone()
        clone_detached: list[bool] = []
        orig_clone_detach = clone.detach
        monkeypatch.setattr(clone, "detach", lambda unpatch_all=True: (clone_detached.append(unpatch_all), orig_clone_detach(unpatch_all=unpatch_all))[1])
        memory_management.load_models_gpu([clone])
        memory_management.load_models_gpu([parent])
        assert clone_detached == [False]
        del clone
    finally:
        memory_management.unload_all_models()
        memory_management.current_loaded_models[:] = orig_loaded

    # 3. Weights pinned via a clone are unpinned once the root parent is garbage collected.
    unpinned_keys: list[str] = []
    monkeypatch.setattr(memory_management, "pin_memory", lambda _t: True)
    monkeypatch.setattr(memory_management, "unpin_memory", lambda _t: unpinned_keys.append("unpinned"))
    root = ModelPatcher(torch.nn.Linear(2, 2, bias=False), load_device=torch.device("cpu"), offload_device=torch.device("cpu"), size=16)
    child = root.clone()
    child.pin_weight_to_device("weight")
    del child
    gc.collect()
    assert unpinned_keys == []
    del root
    gc.collect()
    assert unpinned_keys == ["unpinned"]


def test_sd3_lora_key_map_infers_depth_and_dispatches_via_registry():
    from types import SimpleNamespace

    from backend.nn.dit_registry import get_dit_capability, lora_key_map_for_model
    from backend.nn.sd3 import sd3_lora_key_map
    from modules_forge.packages.comfy.lora import model_lora_keys_unet

    sd = {
        "diffusion_model.x_embedder.proj.weight": torch.zeros(128, 16, 2, 2),
        "diffusion_model.joint_blocks.0.x_block.attn.qkv.weight": torch.zeros(384, 128),
        "diffusion_model.joint_blocks.0.context_block.attn.qkv.weight": torch.zeros(384, 128),
        "diffusion_model.joint_blocks.0.x_block.mlp.fc1.weight": torch.zeros(256, 128),
    }
    explicit = sd3_lora_key_map(sd, depth=2)
    inferred = sd3_lora_key_map(sd)
    assert inferred == explicit
    cap = get_dit_capability("sd3")
    assert cap is not None and cap.lora_key_map is not None
    assert cap.lora_key_map(sd) == explicit

    class _FakeSD3(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = torch.nn.Module()
            self.diffusion_model.config = {"depth": 2}
            self.config = SimpleNamespace(huggingface_repo="stabilityai/stable-diffusion-3.5-large")

        def state_dict(self, *args, **kwargs):
            return sd

    via_unet = model_lora_keys_unet(_FakeSD3())
    assert via_unet["transformer.transformer_blocks.0.attn.to_k"] == ("diffusion_model.joint_blocks.0.x_block.attn.qkv.weight", (0, 128, 128))
    assert lora_key_map_for_model(_FakeSD3(), sd) == explicit

    class _FakeQwen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = torch.nn.Module()
            self.diffusion_model.config = {}
            self.config = SimpleNamespace(huggingface_repo="Qwen/Qwen-Image")

        def state_dict(self, *args, **kwargs):
            return {"diffusion_model.transformer_blocks.0.attn.to_q.weight": torch.zeros(4, 4)}

    qwen_km = model_lora_keys_unet(_FakeQwen())
    assert qwen_km["transformer.transformer_blocks.0.attn.to_q"] == "diffusion_model.transformer_blocks.0.attn.to_q.weight"
    assert qwen_km["lycoris_transformer_blocks_0_attn_to_q"] == "diffusion_model.transformer_blocks.0.attn.to_q.weight"


def test_list_models_respects_list_hidden_files_for_diffusers_dirs(tmp_path, monkeypatch):
    import json

    from remi.testing import webui_state

    with webui_state():
        from modules import sd_models, shared

        hidden_diffusers = tmp_path / ".hidden" / "anima-diffusers"
        (hidden_diffusers / "transformer").mkdir(parents=True)
        (hidden_diffusers / "model_index.json").write_text(json.dumps({"_class_name": "AnimaPipeline"}), encoding="utf-8")
        (hidden_diffusers / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")

        monkeypatch.setattr(sd_models, "checkpoints_list", {})
        monkeypatch.setattr(sd_models, "checkpoint_aliases", {})
        monkeypatch.setattr(sd_models, "model_path", str(tmp_path))
        monkeypatch.setattr(sd_models.cmd_opts, "ckpt_dirs", [], raising=False)
        monkeypatch.setattr(sd_models.cache, "cached_data_for_file", lambda _s, _t, _f, fn: fn())
        monkeypatch.setattr(sd_models.hashes, "sha256_from_cache", lambda *_a, **_k: None)

        monkeypatch.setattr(shared.opts, "list_hidden_files", False, raising=False)
        sd_models.list_models()
        assert not sd_models.checkpoints_list

        monkeypatch.setattr(shared.opts, "list_hidden_files", True, raising=False)
        sd_models.list_models()
        assert any(info.filename == str(hidden_diffusers.resolve()) for info in sd_models.checkpoints_list.values())


def test_count_blocks_linear_and_dir_probe_cache_reads_once(tmp_path, monkeypatch):
    import json

    from backend.nn import anima_diffusers, dit_registry
    from modules_forge.packages.huggingface_guess.detection import count_blocks

    keys = [f"down_blocks.{i}.resnets.0.weight" for i in range(4)] + [f"model.diffusion_model.blocks.{i}.mlp.weight" for i in range(12)]
    assert count_blocks(keys, "down_blocks.{}") == 4
    assert count_blocks(keys, "model.diffusion_model.blocks.{}.") == 12
    assert count_blocks(["down_blocks.0.weight", "down_blocks.2.weight"], "down_blocks.{}") == 1

    model_dir = tmp_path / "anima-dir"
    (model_dir / "transformer").mkdir(parents=True)
    index_path = model_dir / "model_index.json"
    index_path.write_text(json.dumps({"_class_name": "UnrecognizedPipeline"}), encoding="utf-8")
    (model_dir / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"")

    reads: list[str] = []
    orig_open = open

    def _counting_open(file, *args, **kwargs):
        if str(file) == str(index_path):
            reads.append(str(file))
        return orig_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _counting_open)
    assert dit_registry.diffusers_checkpoint_info(model_dir) == (None, None)
    assert len(reads) == 1
    assert anima_diffusers._PROBE_CACHE.get() is None


def test_krea2_derived_lora_aliases_match_conversion_maps():
    from backend.nn import krea_diffusers as kd

    assert kd._LORA_BLOCK_ALIASES["attn.wo"] == ("attn.to_out.0", "attn.to_out")
    assert kd._LORA_BLOCK_ALIASES["attn.wq"] == ("attn.to_q",)
    assert kd._LORA_TOP_ALIASES["first"] == "img_in"
    assert kd._LORA_TOP_ALIASES["last.linear"] == "final_layer.linear"
    assert kd._LORA_TOP_ALIASES["txtfusion.projector"] == "text_fusion.projector"



