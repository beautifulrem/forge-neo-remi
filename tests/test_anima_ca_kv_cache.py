"""Regression tests for bounded zero-sync Anima cross-attention K/V cache."""

from __future__ import annotations

import gc
import weakref

import torch

from backend import memory_management
from backend.nn.anima import Anima
from backend.nn.anima_attention import ANIMA_ATTENTION_MODIFIERS
from backend.operations import using_forge_operations


def _make_tiny_anima(device: torch.device, dtype: torch.dtype, num_blocks: int = 2) -> Anima:
    torch.manual_seed(6)
    with using_forge_operations(dtype=dtype, manual_cast_enabled=False):
        model = Anima(
            in_channels=4,
            out_channels=4,
            patch_spatial=2,
            patch_temporal=1,
            model_channels=64,
            crossattn_emb_channels=32,
            adaln_lora_dim=16,
            num_blocks=num_blocks,
            num_heads=4,
            mlp_ratio=2.0,
        ).to(device=device, dtype=dtype)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05)
    return model.eval()


def test_ca_kv_cache_hits_across_steps_bitwise_exact_and_reduces_projections(monkeypatch):
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if dev.type in ("cuda", "mps") else torch.float32
    model = _make_tiny_anima(dev, dtype, num_blocks=2)

    x = torch.randn(1, 4, 1, 4, 4, device=dev, dtype=dtype)
    ctx = torch.randn(1, 16, 32, device=dev, dtype=dtype)
    ts = [torch.tensor([1.0 - 0.1 * i], device=dev, dtype=dtype) for i in range(4)]

    monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "0")
    with torch.no_grad():
        refs = [model(x, t, ctx) for t in ts]
    assert model._ca_kv_cache.used_bytes == 0

    monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "1")
    kv_calls = [0]
    orig_cls_ckv = model.blocks[0].cross_attn.__class__.compute_kv

    def _cls_spy(self_ca, context, value_context=None):
        kv_calls[0] += 1
        return orig_cls_ckv(self_ca, context, value_context)

    monkeypatch.setattr(model.blocks[0].cross_attn.__class__, "compute_kv", _cls_spy)
    with torch.no_grad():
        outs = [model(x, t, ctx) for t in ts]

    assert kv_calls[0] == 2
    assert model._ca_kv_cache.used_bytes > 0
    for y_fast, y_ref in zip(outs, refs, strict=True):
        assert torch.equal(y_fast.view(torch.int16), y_ref.view(torch.int16))

    memory_management.soft_empty_cache()
    assert model._ca_kv_cache.used_bytes == 0


def test_ca_kv_cache_invalidation_on_mutation_inference_mode_hooks_and_budget(monkeypatch):
    dev = torch.device("cpu")
    dtype = torch.float32
    model = _make_tiny_anima(dev, dtype, num_blocks=2)
    x = torch.randn(1, 4, 1, 4, 4, device=dev, dtype=dtype)
    t = torch.tensor([0.5], device=dev, dtype=dtype)
    ctx = torch.randn(1, 16, 32, device=dev, dtype=dtype)

    # 1. Normal tensor in-place mutation invalidates cache immediately
    with torch.no_grad():
        y1 = model(x, t, ctx)
        ctx.add_(2.5)
        y2 = model(x, t, ctx)
    monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "0")
    with torch.no_grad():
        y2_ref = model(x, t, ctx)
    monkeypatch.delenv("REMI_ANIMA_CA_KV_CACHE", raising=False)
    assert not torch.equal(y1, y2)
    assert torch.equal(y2, y2_ref)

    # 2. inference_mode() tensor in-place mutation invalidates cache via snapshot compare
    with torch.inference_mode():
        ctx_inf = torch.randn(1, 16, 32, device=dev, dtype=dtype)
        yi1 = model(x, t, ctx_inf)
        assert model._ca_kv_cache.used_bytes > 0
        ctx_inf.add_(3.0)
        yi2 = model(x, t, ctx_inf)
    monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "0")
    with torch.inference_mode():
        yi2_ref = model(x, t, ctx_inf)
    monkeypatch.delenv("REMI_ANIMA_CA_KV_CACHE", raising=False)
    assert not torch.equal(yi1, yi2)
    assert torch.equal(yi2, yi2_ref)

    # 3. Weight in-place mutation invalidates cache immediately
    with torch.no_grad():
        yw1 = model(x, t, ctx)
        model.blocks[0].cross_attn.k_proj.weight.add_(0.25)
        yw2 = model(x, t, ctx)
    monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "0")
    with torch.no_grad():
        yw2_ref = model(x, t, ctx)
    monkeypatch.delenv("REMI_ANIMA_CA_KV_CACHE", raising=False)
    assert not torch.equal(yw1, yw2)
    assert torch.equal(yw2, yw2_ref)

    # 4. Forward hook, ANIMA_ATTENTION_MODIFIERS, and byte budget cap bypass cleanly
    hook_hits = [0]
    h = model.blocks[0].cross_attn.k_proj.register_forward_hook(lambda _m, _i, o: hook_hits.__setitem__(0, hook_hits[0] + 1) or o)
    with torch.no_grad():
        model(x, t, ctx)
        model(x, t, ctx)
    h.remove()
    assert hook_hits[0] == 2

    with torch.no_grad():
        model(x, t, ctx, transformer_options={ANIMA_ATTENTION_MODIFIERS: [lambda nxt, q, k, v, **kw: nxt(q, k, v)]})
    assert model._ca_kv_cache.used_bytes == 0

    model._ca_kv_cache._max_bytes = 1
    with torch.no_grad():
        model(x, t, ctx)
    assert model._ca_kv_cache.used_bytes == 0

    # 5. _apply clears cache & dead Anima models are GC'd cleanly despite global WeakSet hook
    model._ca_kv_cache._max_bytes = 160 * 1024 * 1024
    with torch.no_grad():
        model(x, t, ctx)
    assert model._ca_kv_cache.used_bytes > 0
    model.to(dev)
    assert model._ca_kv_cache.used_bytes == 0

    mref = weakref.ref(model)
    del model
    gc.collect()
    assert mref() is None


def test_zero_sync_tagged_condition_pipeline_hits_without_torch_equal_and_catches_mutations(monkeypatch):
    from backend.modules.k_model import KModel
    from backend.nn import _anima_kv_cache
    from backend.sampling.condition import ConditionCrossAttn, compile_weighted_conditions
    from backend.sampling.sampling_function import calc_cond_uncond_batch
    from modules.prompt_parser import ComposableScheduledPromptConditioning, MulticondLearnedConditioning, ScheduledPromptConditioning, reconstruct_multicond_batch

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if dev.type in ("cuda", "mps") else torch.float32
    model = _make_tiny_anima(dev, dtype, num_blocks=2)

    class _IdentityPredictor:
        def calculate_input(self, sigma, x):
            return x

        def timestep(self, t):
            return t

        def calculate_denoised(self, sigma, model_output, x):
            return model_output

    km = KModel.__new__(KModel)
    torch.nn.Module.__init__(km)
    km.diffusion_model = model
    km.predictor = _IdentityPredictor()
    km.computation_dtype = dtype
    km.memory_required = lambda shape: 0

    src_dev = dev if dev.type == "cuda" else torch.device("cpu")
    with torch.inference_mode():
        raw_src = torch.randn(1, 16, 32, device=src_dev, dtype=torch.float16)
        with torch.inference_mode(False), torch.no_grad():
            src_cond = raw_src.clone()
        mc = MulticondLearnedConditioning(
            shape=(1, 16, 32),
            batch=[[ComposableScheduledPromptConditioning([ScheduledPromptConditioning(end_at_step=8, cond=src_cond)], weight=1.0)]],
        )
        x = torch.randn(1, 4, 1, 4, 4, device=dev, dtype=torch.float32)
        ts = [torch.tensor([1.0 - 0.1 * i], device=dev, dtype=torch.float32) for i in range(4)]

        monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "0")
        refs = []
        for step, t in enumerate(ts):
            comp, text_cond = reconstruct_multicond_batch(mc, step)
            compiled = compile_weighted_conditions(text_cond, comp)
            out_c, _ = calc_cond_uncond_batch(km, compiled, None, x, t, {})
            refs.append(out_c)

        monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "1")
        kv_calls = [0]
        orig_cls_ckv = model.blocks[0].cross_attn.__class__.compute_kv

        def _cls_spy(self_ca, context, value_context=None):
            kv_calls[0] += 1
            return orig_cls_ckv(self_ca, context, value_context)

        monkeypatch.setattr(model.blocks[0].cross_attn.__class__, "compute_kv", _cls_spy)

        orig_equal = torch.equal

        def _forbid_equal(*args, **kwargs):
            raise AssertionError("torch.equal must NOT be called on zero-sync tagged ConditionCrossAttn")

        monkeypatch.setattr(_anima_kv_cache.torch, "equal", _forbid_equal)

        outs = []
        for step, t in enumerate(ts):
            comp, text_cond = reconstruct_multicond_batch(mc, step)
            compiled = compile_weighted_conditions(text_cond, comp)
            out_c, _ = calc_cond_uncond_batch(km, compiled, None, x, t, {})
            outs.append(out_c)

        assert kv_calls[0] == 2
        assert model._ca_kv_cache._ctx_snap is None
        assert model._ca_kv_cache.used_bytes > 0
        for y_fast, y_ref in zip(outs, refs, strict=True):
            assert orig_equal(y_fast, y_ref)

        # Mutating source tensor C0 in-place invalidates cache immediately without torch.equal
        src_cond.add_(1.5)
        comp, text_cond = reconstruct_multicond_batch(mc, 0)
        y_mut_src, _ = calc_cond_uncond_batch(km, compile_weighted_conditions(text_cond, comp), None, x, ts[0], {})
        assert kv_calls[0] == 4

        # Mutating cloned step tensor (or a view of it) between concat and apply_model invalidates tag
        comp, text_cond = reconstruct_multicond_batch(mc, 0)
        cond_obj = compile_weighted_conditions(text_cond, comp)[0]["model_conds"]["c_crossattn"]
        assert isinstance(cond_obj, ConditionCrossAttn)
        c_step_mut = cond_obj.process_cond(1, dev, area=None).concat([])
        c_step_mut.view(-1)[:4].add_(5.0)
        y_mut_step = km.apply_model(x, ts[0], c_crossattn=c_step_mut)
        assert kv_calls[0] == 6

        # Batch-mismatch fallback to super().process_cond(batch_size, device, **kwargs) must work
        c_b2 = cond_obj.process_cond(2, dev, area=None).concat([])
        assert c_b2.shape[0] == 2

        monkeypatch.undo()
        monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "0")
        comp, text_cond = reconstruct_multicond_batch(mc, 0)
        ref_mut_src, _ = calc_cond_uncond_batch(km, compile_weighted_conditions(text_cond, comp), None, x, ts[0], {})
        c_step_ref = compile_weighted_conditions(text_cond, comp)[0]["model_conds"]["c_crossattn"].process_cond(1, dev, area=None).concat([])
        c_step_ref.view(-1)[:4].add_(5.0)
        ref_mut_step = km.apply_model(x, ts[0], c_crossattn=c_step_ref)

        assert torch.equal(y_mut_src, ref_mut_src)
        assert torch.equal(y_mut_step, ref_mut_step)


    # Simulate real forge_loader() inference-mode parameters (p.is_inference() == True):
    # cache must still hit without torch.equal across steps and match uncached reference bitwise.
    with torch.inference_mode():
        inf_model = _make_tiny_anima(dev, dtype, num_blocks=2)
        assert next(inf_model.blocks[0].cross_attn.k_proj.parameters()).is_inference()
        km_inf = KModel.__new__(KModel)
        torch.nn.Module.__init__(km_inf)
        km_inf.diffusion_model = inf_model
        km_inf.predictor = _IdentityPredictor()
        km_inf.computation_dtype = dtype
        km_inf.memory_required = lambda shape: 0

        monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "0")
        inf_refs = [calc_cond_uncond_batch(km_inf, compile_weighted_conditions(*reconstruct_multicond_batch(mc, i)[::-1]), None, x, t, {})[0] for i, t in enumerate(ts)]

        monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "1")
        inf_kv_calls = [0]
        orig_inf_ckv = inf_model.blocks[0].cross_attn.__class__.compute_kv
        monkeypatch.setattr(inf_model.blocks[0].cross_attn.__class__, "compute_kv", lambda s, c, vc=None: (inf_kv_calls.__setitem__(0, inf_kv_calls[0] + 1), orig_inf_ckv(s, c, vc))[1])
        orig_eq = torch.equal
        monkeypatch.setattr(_anima_kv_cache.torch, "equal", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no torch.equal")))
        inf_outs = [calc_cond_uncond_batch(km_inf, compile_weighted_conditions(*reconstruct_multicond_batch(mc, i)[::-1]), None, x, t, {})[0] for i, t in enumerate(ts)]
        assert inf_kv_calls[0] == 2
        assert inf_model._ca_kv_cache.used_bytes > 0
        for yf, yr in zip(inf_outs, inf_refs, strict=True):
            assert orig_eq(yf, yr)


def test_exception_cancellation_oom_and_batch_gt1_recovery(monkeypatch):
    """Stress-test TLS context restoration, cache invalidation, and clean recovery after mid-job failures."""
    from backend.nn import _anima_kv_cache

    dev = torch.device("cpu")
    model = _make_tiny_anima(dev, torch.float32, num_blocks=2)
    x = torch.randn(1, 4, 1, 4, 4, device=dev, dtype=torch.float32)
    t = torch.tensor([0.5], device=dev, dtype=torch.float32)
    ctx = torch.randn(1, 16, 32, device=dev, dtype=torch.float32)

    with torch.no_grad():
        ref_b1 = model(x, t, ctx)

    for exc in (KeyboardInterrupt("cancelled"), MemoryError("simulated OOM"), RuntimeError("boom")):
        raised = False

        def _fail_hook(_m, _inp, _exc=exc):
            raise _exc

        h = model.blocks[1].register_forward_pre_hook(_fail_hook)
        try:
            with torch.no_grad():
                model(x, t, ctx)
        except BaseException as caught:
            assert caught is exc
            raised = True
        finally:
            h.remove()
        assert raised
        assert _anima_kv_cache.current_cache() is None

        memory_management.soft_empty_cache()
        assert model._ca_kv_cache.used_bytes == 0
        with torch.no_grad():
            y_ok = model(x, t, ctx)
        assert torch.equal(y_ok, ref_b1)

    x_b2 = torch.randn(2, 4, 1, 4, 4, device=dev, dtype=torch.float32)
    t_b2 = torch.tensor([0.5, 0.25], device=dev, dtype=torch.float32)
    ctx_b2 = torch.randn(2, 16, 32, device=dev, dtype=torch.float32)
    with torch.no_grad():
        y_b2_fast = model(x_b2, t_b2, ctx_b2)
    monkeypatch.setenv("REMI_ANIMA_CA_KV_CACHE", "0")
    with torch.no_grad():
        y_b2_ref = model(x_b2, t_b2, ctx_b2)
    assert torch.equal(y_b2_fast, y_b2_ref)
