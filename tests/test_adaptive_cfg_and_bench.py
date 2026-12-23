"""Tests for PR 5: Universal Adaptive Unconditional CFG Caching (FasterCache)
and the 6-model full-precision acceleration benchmark harness."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from backend.sampling import adaptive_cfg as acfg
from backend.sampling import sampling_function as sf
from tools.perf import bench_accel_suite


def test_adaptive_cfg_env_mode_and_frequency_compensation(monkeypatch):
    monkeypatch.delenv("REMI_ADAPTIVE_CFG_CACHE", raising=False)
    assert acfg.adaptive_cfg_env_mode() == "auto"
    monkeypatch.setenv("REMI_ADAPTIVE_CFG_CACHE", "1")
    assert acfg.adaptive_cfg_env_mode() == "1"
    monkeypatch.setenv("REMI_ADAPTIVE_CFG_CACHE", "0")
    assert acfg.adaptive_cfg_env_mode() == "0"
    monkeypatch.delenv("REMI_ADAPTIVE_CFG_CACHE")

    # 2D Fourier frequency compensation on 4D & 5D latents + non-spatial passthrough
    torch.manual_seed(0)
    delta4 = torch.randn(1, 4, 16, 16)
    mask_cache: dict = {}
    comp4 = acfg.frequency_compensate_delta(delta4, high_freq_boost=0.15, freq_cutoff=0.25, progress=0.8, mask_cache=mask_cache)
    assert comp4.shape == delta4.shape and comp4.dtype == delta4.dtype
    assert len(mask_cache) == 1
    # Zero boost returns exact input
    torch.testing.assert_close(acfg.frequency_compensate_delta(delta4, high_freq_boost=0.0, freq_cutoff=0.25, progress=0.5), delta4)
    # 5D video/Anima latent
    delta5 = torch.randn(1, 16, 1, 16, 16)
    comp5 = acfg.frequency_compensate_delta(delta5, high_freq_boost=0.12, freq_cutoff=0.25, progress=0.5, mask_cache=mask_cache)
    assert comp5.shape == delta5.shape and torch.isfinite(comp5).all()
    # Non-spatial 2D tensor passes through untouched
    delta2 = torch.randn(2, 16)
    assert acfg.frequency_compensate_delta(delta2, high_freq_boost=0.2, freq_cutoff=0.25, progress=0.5) is delta2
    # Cache eviction when exceeding 8 distinct shapes
    for sz in range(4, 14):
        acfg.frequency_compensate_delta(torch.randn(1, 2, sz, sz), high_freq_boost=0.1, freq_cutoff=0.25, progress=0.5, mask_cache=mask_cache)
    assert len(mask_cache) <= 8


def test_adaptive_cfg_cache_schedule_drift_gating_and_resets(monkeypatch):
    monkeypatch.delenv("REMI_ADAPTIVE_CFG_CACHE", raising=False)
    cfg = acfg.AdaptiveCFGCacheConfig(warmup_steps=2, cooldown_steps=1, max_consecutive=2, drift_thresh=0.25, high_freq_boost=0.10)
    cache = acfg.AdaptiveCFGCache(cfg)
    sigmas = torch.linspace(1.0, 0.1, 8)  # 7 steps: 0..6
    opts = {"transformer_options": {"sampling_sigmas": sigmas}}
    x = torch.randn(1, 4, 8, 8)
    cond = [{"cross_attn": torch.zeros(1, 4, 8)}]
    uncond = [{"cross_attn": torch.zeros(1, 4, 8)}]

    # Steps 0 & 1: warmup -> full evaluation
    for s in (0, 1):
        u_out, tok = cache.before_eval(cond, uncond, x, sigmas[s : s + 1], 5.0, opts)
        assert u_out is uncond and tok is not None and tok.skipped is False
        c_p = torch.ones_like(x) * (2.0 - 0.05 * s)
        u_p = torch.ones_like(x) * (1.0 - 0.05 * s)
        res_u = cache.after_eval(c_p, u_p, tok)
        torch.testing.assert_close(res_u, u_p)

    # Step 2: post-warmup, low drift -> uncond SKIPPED!
    u_out2, tok2 = cache.before_eval(cond, uncond, x, sigmas[2:3], 5.0, opts)
    assert u_out2 is None and tok2 is not None and tok2.skipped is True
    c_p2 = torch.ones_like(x) * 1.9
    recon_u2 = cache.after_eval(c_p2, torch.zeros_like(x), tok2)
    # Constant field has zero high-freq component, so recon_u2 = c_p2 - delta = 1.9 - 1.0 = 0.9
    torch.testing.assert_close(recon_u2, torch.ones_like(x) * 0.9, atol=1e-4, rtol=1e-4)

    # Step 3: 2nd consecutive skip allowed (max_consecutive=2)
    u_out3, tok3 = cache.before_eval(cond, uncond, x, sigmas[3:4], 5.0, opts)
    assert u_out3 is None and tok3 is not None and tok3.skipped is True
    cache.after_eval(c_p2, torch.zeros_like(x), tok3)

    # Step 4: max_consecutive reached -> forced full refresh
    u_out4, tok4 = cache.before_eval(cond, uncond, x, sigmas[4:5], 5.0, opts)
    assert u_out4 is uncond and tok4 is not None and tok4.skipped is False
    # Inject large drift on delta -> forces refresh on step 5 too
    cache.after_eval(torch.ones_like(x) * 5.0, torch.zeros_like(x), tok4)
    u_out5, tok5 = cache.before_eval(cond, uncond, x, sigmas[5:6], 5.0, opts)
    assert u_out5 is uncond and tok5 is not None and tok5.skipped is False
    cache.after_eval(torch.ones_like(x) * 5.0, torch.zeros_like(x), tok5)

    # Step 6 (last step, inside cooldown_steps=1) -> forced full evaluation
    u_out6, tok6 = cache.before_eval(cond, uncond, x, sigmas[6:7], 5.0, opts)
    assert u_out6 is uncond and tok6 is not None and tok6.skipped is False
    cache.after_eval(torch.ones_like(x) * 5.0, torch.zeros_like(x), tok6)

    st = cache.stats()
    assert st["total_steps"] == 7 and st["uncond_skipped"] == 2 and st["skip_ratio"] == pytest.approx(2 / 7)

    # Shape change or sigma jump resets cache cleanly
    x_new = torch.randn(1, 4, 16, 16)
    u_new, tok_new = cache.before_eval(cond, uncond, x_new, sigmas[2:3], 5.0, opts)
    assert u_new is uncond and tok_new is not None and tok_new.skipped is False


def test_adaptive_cfg_bypasses_and_sampling_function_inner_integration(monkeypatch):
    monkeypatch.delenv("REMI_ADAPTIVE_CFG_CACHE", raising=False)
    x = torch.randn(1, 4, 8, 8)
    cond = [{"cross_attn": torch.ones(1, 2, 4)}]
    uncond = [{"cross_attn": torch.zeros(1, 2, 4)}]
    sigmas = torch.linspace(1.0, 0.1, 6)

    # attach_adaptive_cfg_cache clones patcher and wires model_options
    class _FakePatcher:
        def __init__(self):
            self.model_options = {"transformer_options": {"sampling_sigmas": sigmas}}

        def clone(self):
            c = _FakePatcher()
            c.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
            return c

    patched = acfg.attach_adaptive_cfg_cache(_FakePatcher(), acfg.AdaptiveCFGCacheConfig(warmup_steps=1, cooldown_steps=0, max_consecutive=2))
    assert isinstance(patched.model_options[acfg._MODEL_OPTIONS_KEY], acfg.AdaptiveCFGCacheConfig)
    cache = acfg.resolve_cfg_cache(patched.model_options)
    assert isinstance(cache, acfg.AdaptiveCFGCache)
    assert acfg.resolve_cfg_cache(patched.model_options) is cache

    # Distinct sampling trajectories (distinct sampling_sigmas or run owners) get isolated caches
    class _FakeRun:
        pass

    opts_a = {**patched.model_options, "transformer_options": {"sampling_sigmas": torch.linspace(1.0, 0.1, 6)}}
    opts_b = {**patched.model_options, "transformer_options": {"sampling_sigmas": torch.linspace(1.0, 0.1, 6)}}
    assert acfg.resolve_cfg_cache(opts_a) is not acfg.resolve_cfg_cache(opts_b)

    # Bypasses: CFG=1, disable_cfg1_optimization, sampler_cfg_function, sampler_post_cfg_function, regional/area cond, kill switch REMI_ADAPTIVE_CFG_CACHE=0
    assert cache.before_eval(cond, uncond, x, sigmas[0:1], 1.0, patched.model_options) == (uncond, None)
    assert cache.before_eval(cond, uncond, x, sigmas[0:1], 5.0, {**patched.model_options, "disable_cfg1_optimization": True}) == (uncond, None)
    assert cache.before_eval(cond, uncond, x, sigmas[0:1], 5.0, {**patched.model_options, "sampler_cfg_function": lambda a: a["cond"]}) == (uncond, None)
    assert cache.before_eval(cond, uncond, x, sigmas[0:1], 5.0, {**patched.model_options, "sampler_post_cfg_function": [lambda a: a["denoised"]]}) == (uncond, None)
    unsafe_wrapper = lambda fn, a: fn(a["input"], a["timestep"], **a["c"])  # noqa: E731
    unsafe_wrapper.__spectrum_cache_safe__ = False
    assert cache.before_eval(cond, uncond, x, sigmas[0:1], 5.0, {**patched.model_options, "model_function_wrapper": unsafe_wrapper}) == (uncond, None)
    assert cache.before_eval(cond, uncond, x, sigmas[0:1], 5.0, {**patched.model_options, "transformer_options": {"sampling_sigmas": sigmas, "forge_spectrum_force_actual": (lambda *_: True,)}}) == (uncond, None)
    assert cache.before_eval([{**cond[0], "area": (4, 4, 0, 0)}], uncond, x, sigmas[0:1], 5.0, patched.model_options) == (uncond, None)
    monkeypatch.setenv("REMI_ADAPTIVE_CFG_CACHE", "0")
    assert acfg.resolve_cfg_cache(patched.model_options) is None
    monkeypatch.setenv("REMI_ADAPTIVE_CFG_CACHE", "1")
    # Env-enabled cache persists across per-call model_options copies via run owner
    env_owner = _FakeRun()
    c_env1 = acfg.resolve_cfg_cache({acfg._RUN_OWNER_KEY: env_owner})
    c_env2 = acfg.resolve_cfg_cache({acfg._RUN_OWNER_KEY: env_owner})
    assert isinstance(c_env1, acfg.AdaptiveCFGCache) and c_env1 is c_env2
    monkeypatch.delenv("REMI_ADAPTIVE_CFG_CACHE")

    # End-to-end sampling_function_inner integration: step 0 evaluates both; step 1 skips uncond; denoised_callback bypasses
    eval_log: list[bool] = []

    def fake_calc(_model, _c, u, x_in, _t, _opts):
        eval_log.append(u is not None)
        return x_in + 1.0, (x_in + 0.2 if u is not None else torch.zeros_like(x_in))

    model_obj = SimpleNamespace()
    with patch.object(sf, "calc_cond_uncond_batch", side_effect=fake_calc):
        out0 = sf.sampling_function_inner(model_obj, x, sigmas[0:1], uncond, cond, 5.0, {**patched.model_options})
        out1 = sf.sampling_function_inner(model_obj, x, sigmas[1:2], uncond, cond, 5.0, {**patched.model_options})
        sf.sampling_function_inner(model_obj, x, sigmas[2:3], uncond, cond, 5.0, {**patched.model_options}, denoised_callback=lambda c, u, _h: (c, u))
    assert eval_log == [True, False, True]
    torch.testing.assert_close(out1, out0, atol=1e-4, rtol=1e-4)

    # sampling_cleanup explicitly evicts and resets both sigma-owned and fallback denoiser-owned caches
    assert id(sigmas) in acfg._RUN_CACHES
    fallback_owner = _FakeRun()
    fake_model = SimpleNamespace(diffusion_model=None, current_weight_patches_uuid="u1")
    fallback_cache = acfg.resolve_cfg_cache(
        {acfg._MODEL_OPTIONS_KEY: acfg.AdaptiveCFGCacheConfig(warmup_steps=1), acfg._RUN_OWNER_KEY: fallback_owner},
        model=fake_model,
    )
    assert fallback_cache is not None and id(fallback_owner) in acfg._RUN_CACHES
    fake_unet = SimpleNamespace(list_controlnets=lambda: [], model=fake_model, model_options=patched.model_options)
    with patch.object(sf.memory_management, "soft_empty_cache"):
        sf.sampling_cleanup(fake_unet)
    assert id(sigmas) not in acfg._RUN_CACHES
    assert id(fallback_owner) not in acfg._RUN_CACHES
    assert cache._delta is None

    # Fast refiner handoff (_refiner_pass flip or weight UUID change) forces a fresh full evaluation
    ref_owner = _FakeRun()
    ref_owner._refiner_pass = False
    ref_cache = acfg.AdaptiveCFGCache(acfg.AdaptiveCFGCacheConfig(warmup_steps=1, cooldown_steps=0, max_consecutive=3, drift_thresh=0.5))
    ref_opts = {"transformer_options": {"sampling_sigmas": sigmas}, acfg._RUN_OWNER_KEY: ref_owner}
    u0, t0 = ref_cache.before_eval(cond, uncond, x, sigmas[0:1], 5.0, ref_opts, model=fake_model)
    assert u0 is uncond and t0 is not None and not t0.skipped
    ref_cache.after_eval(torch.ones_like(x), torch.zeros_like(x), t0)
    ref_owner._refiner_pass = True
    u1, t1 = ref_cache.before_eval(cond, uncond, x, sigmas[1:2], 5.0, ref_opts, model=fake_model)
    assert u1 is uncond and t1 is not None and not t1.skipped and t1.reset_needed is True


def test_bench_accel_suite_smoke_covers_all_six_models(tmp_path):
    out_json = tmp_path / "bench.json"
    rc = bench_accel_suite.main(["--device", "cpu", "--smoke", "--json", str(out_json)])
    assert rc == 0
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    models_tested = {row["model"] for row in rows}
    assert {"Anima", "FLUX", "Qwen-Image", "MOSS-Image", "Z-Image", "SDXL"}.issubset(models_tested)
    # Every PR 4 BlockPrefetch row achieves bitwise exactness (max_abs_err == 0.0)
    pf_rows = [r for r in rows if r["mode"] == "PR4 BlockPrefetch"]
    assert len(pf_rows) == 6
    assert all(r["max_abs_err"] == 0.0 for r in pf_rows)


def test_adaptive_cfg_prompt_schedule_refresh_and_exception_safety():
    from backend.sampling.condition import stack_single_cond

    cfg = acfg.AdaptiveCFGCacheConfig(warmup_steps=1, cooldown_steps=0, max_consecutive=3, drift_thresh=0.5)
    cache = acfg.AdaptiveCFGCache(cfg)
    x = torch.randn(1, 4, 8, 8)
    sigmas = torch.linspace(1.0, 0.1, 6)
    opts = {"transformer_options": {"sampling_sigmas": sigmas}}
    src_c = torch.randn(4, 8)
    src_u = torch.randn(4, 8)
    c1_a = [{"model_conds": {"c_crossattn": SimpleNamespace(cond=stack_single_cond(src_c))}}]
    u1_a = [{"model_conds": {"c_crossattn": SimpleNamespace(cond=stack_single_cond(src_u))}}]
    c1_b = [{"model_conds": {"c_crossattn": SimpleNamespace(cond=stack_single_cond(src_c))}}]
    u1_b = [{"model_conds": {"c_crossattn": SimpleNamespace(cond=stack_single_cond(src_u))}}]

    # Warmup step 0 succeeds; fresh stack_single_cond clones of the same source keep identical fingerprint
    u_arg, tok = cache.before_eval(c1_a, u1_a, x, sigmas[0:1], 5.0, opts)
    assert u_arg is u1_a and tok is not None and not tok.skipped
    cache.after_eval(torch.ones_like(x), torch.zeros_like(x), tok)
    assert cache.stats()["total_steps"] == 1

    # Repeated step_idx (e.g. Heun corrector at step 0) denies skipping
    u_rep, tok_rep = cache.before_eval(c1_b, u1_b, x, sigmas[0:1], 5.0, opts)
    assert u_rep is u1_b and tok_rep is not None and not tok_rep.skipped

    # Simulated exception during eval_fn at step 1 does NOT corrupt counters or skip state
    u_arg1, tok1 = cache.before_eval(c1_b, u1_b, x, sigmas[1:2], 5.0, opts)
    assert u_arg1 is None and tok1 is not None and tok1.skipped
    assert cache.stats()["total_steps"] == 1
    assert cache.stats()["uncond_skipped"] == 0

    # Prompt schedule change (different source tensor) forces full refresh; atomic commit on store failure
    c2 = [{"model_conds": {"c_crossattn": SimpleNamespace(cond=stack_single_cond(torch.randn(4, 8)))}}]
    u_arg2, tok2 = cache.before_eval(c2, u1_b, x, sigmas[1:2], 5.0, opts)
    assert u_arg2 is u1_b and tok2 is not None and not tok2.skipped
    with patch.object(cache, "_store_tensor", side_effect=RuntimeError("OOM")), pytest.raises(RuntimeError, match="OOM"):
        cache.after_eval(torch.ones_like(x) * 1.1, torch.zeros_like(x), tok2)
    # Fingerprint was NOT updated on failed refresh, so retry still forces full evaluation
    u_retry, tok_retry = cache.before_eval(c2, u1_b, x, sigmas[1:2], 5.0, opts)
    assert u_retry is u1_b and tok_retry is not None and not tok_retry.skipped
    cache.after_eval(torch.ones_like(x) * 1.1, torch.zeros_like(x), tok_retry)
    assert cache.stats()["total_steps"] == 2

    # Inference-mode conditioning tensors (e.g. SDXL) compare exact contents without _version error
    with torch.inference_mode():
        t_inf1 = torch.zeros(1, 128)
        t_inf2 = torch.zeros(1, 128)
        t_inf2[0, 1] = 1.0  # single interior element change must invalidate cache!
        inf_c1 = [{"model_conds": {"c_crossattn": SimpleNamespace(cond=t_inf1)}}]
        inf_c1_clone = [{"model_conds": {"c_crossattn": SimpleNamespace(cond=t_inf1.clone())}}]
        inf_c2 = [{"model_conds": {"c_crossattn": SimpleNamespace(cond=t_inf2)}}]
        inf_u = [{"model_conds": {"c_crossattn": SimpleNamespace(cond=torch.zeros(1, 128))}}]
        inf_cache = acfg.AdaptiveCFGCache(acfg.AdaptiveCFGCacheConfig(warmup_steps=1, cooldown_steps=0, max_consecutive=3, drift_thresh=0.5))
        u_i0, tok_i0 = inf_cache.before_eval(inf_c1, inf_u, x, sigmas[0:1], 5.0, opts)
        assert u_i0 is inf_u and tok_i0 is not None and not tok_i0.skipped
        inf_cache.after_eval(torch.ones_like(x), torch.zeros_like(x), tok_i0)
        # Identical inference clone reuses cache
        u_i1, tok_i1 = inf_cache.before_eval(inf_c1_clone, inf_u, x, sigmas[1:2], 5.0, opts)
        assert u_i1 is None and tok_i1 is not None and tok_i1.skipped
        inf_cache.after_eval(torch.ones_like(x), torch.zeros_like(x), tok_i1)
        # Single-element modification forces full refresh
        u_i2, tok_i2 = inf_cache.before_eval(inf_c2, inf_u, x, sigmas[2:3], 5.0, opts)
        assert u_i2 is inf_u and tok_i2 is not None and not tok_i2.skipped

    # run_with_cfg_cache recovers gracefully if after_eval raises during storage or reconstruction
    rec_cache = acfg.AdaptiveCFGCache(acfg.AdaptiveCFGCacheConfig(warmup_steps=1, cooldown_steps=0, max_consecutive=2))
    rec_opts = {**opts, acfg._MODEL_OPTIONS_KEY: rec_cache}
    eval_calls = []

    def eval_stub(_m, _c, u, x_in, _t, _o):
        eval_calls.append(u is not None)
        return x_in + 1.0, (x_in + 0.5 if u is not None else torch.zeros_like(x_in))

    with patch.object(rec_cache, "after_eval", side_effect=RuntimeError("cache store OOM")):
        cp, up = acfg.run_with_cfg_cache(eval_stub, None, c1_a, u1_a, x, sigmas[0:1], 5.0, rec_opts)
        torch.testing.assert_close(up, x + 0.5)
    # Normal warmup then skipped-step reconstruction failure falls back to direct eval
    acfg.run_with_cfg_cache(eval_stub, None, c1_a, u1_a, x, sigmas[0:1], 5.0, rec_opts)
    with patch.object(rec_cache, "after_eval", side_effect=RuntimeError("fft OOM")):
        cp2, up2 = acfg.run_with_cfg_cache(eval_stub, None, c1_b, u1_b, x, sigmas[1:2], 5.0, rec_opts)
        torch.testing.assert_close(up2, x + 0.5)
    assert eval_calls == [True, True, False, True]

    # Timestep-bounded conditioning bypasses caching cleanly
    c_timed = [{"c": torch.randn(1, 4, 8), "timestep_start": 0.5}]
    u_arg3, tok3 = cache.before_eval(c_timed, u1_b, x, sigmas[2:3], 5.0, opts)
    assert u_arg3 is u1_b and tok3 is None
