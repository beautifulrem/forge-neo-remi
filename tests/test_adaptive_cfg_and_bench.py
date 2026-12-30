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
    assert acfg.new_run_cache(20) is None
    monkeypatch.setenv("REMI_ADAPTIVE_CFG_CACHE", "1")
    assert isinstance(acfg.new_run_cache(20), acfg.AdaptiveCFGCache)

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


def test_adaptive_cfg_cache_schedule_drift_gating_and_resets():
    cfg = acfg.AdaptiveCFGCacheConfig(warmup_ratio=0.0, warmup_steps=2, cooldown_steps=1, max_consecutive=2, drift_thresh=0.25, high_freq_boost=0.10)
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

    # By default the composition steps (the first 30%) always evaluate both branches
    default = acfg.AdaptiveCFGCache()
    default._delta = x
    assert [default._can_skip(step, 30) for step in (3, 8, 9, 27, 28)] == [False, False, True, True, False]

    # Shape change or sigma jump resets cache cleanly
    x_new = torch.randn(1, 4, 16, 16)
    u_new, tok_new = cache.before_eval(cond, uncond, x_new, sigmas[2:3], 5.0, opts)
    assert u_new is uncond and tok_new is not None and tok_new.skipped is False


def test_adaptive_cfg_bypasses_and_sampling_function_inner_integration():
    from backend.diffusion_engine.qwen import true_cfg_norm

    x = torch.randn(1, 4, 8, 8)
    cond = [{"cross_attn": torch.ones(1, 2, 4)}]
    uncond = [{"cross_attn": torch.zeros(1, 2, 4)}]
    sigmas = torch.linspace(1.0, 0.1, 6)
    opts = {"transformer_options": {"sampling_sigmas": sigmas}}
    cache = acfg.AdaptiveCFGCache(acfg.AdaptiveCFGCacheConfig(warmup_ratio=0.0, warmup_steps=1, cooldown_steps=0, max_consecutive=2))

    def bypassed(cond_scale=5.0, cond=cond, **extra):
        return cache.before_eval(cond, uncond, x, sigmas[0:1], cond_scale, {**opts, **extra}) == (uncond, None)

    unsafe_wrapper = lambda fn, a: fn(a["input"], a["timestep"], **a["c"])  # noqa: E731
    unsafe_wrapper.__spectrum_cache_safe__ = False
    assert bypassed(cond_scale=1.0)
    assert bypassed(disable_cfg1_optimization=True)
    assert bypassed(sampler_cfg_function=lambda a: a["cond"])
    assert bypassed(sampler_post_cfg_function=[lambda a: a["denoised"]])
    assert bypassed(model_function_wrapper=unsafe_wrapper)
    assert bypassed(transformer_options={"sampling_sigmas": sigmas, "forge_spectrum_force_actual": (lambda *_: True,)})
    assert bypassed(cond=[{**cond[0], "area": (4, 4, 0, 0)}])
    # Qwen-Image's own rescale reads the conditional prediction only
    assert not bypassed(sampler_post_cfg_function=[true_cfg_norm])

    # step 0 evaluates both branches, step 1 skips the unconditional one; a denoised_callback gets the real one
    eval_log: list[bool] = []

    def fake_calc(_model, _c, u, x_in, _t, _opts):
        eval_log.append(u is not None)
        return x_in + 1.0, (x_in + 0.2 if u is not None else torch.zeros_like(x_in))

    with patch.object(sf, "calc_cond_uncond_batch", side_effect=fake_calc):
        out0 = sf.sampling_function_inner(None, x, sigmas[0:1], uncond, cond, 5.0, opts, cfg_cache=cache)
        out1 = sf.sampling_function_inner(None, x, sigmas[1:2], uncond, cond, 5.0, opts, cfg_cache=cache)
        sf.sampling_function_inner(None, x, sigmas[2:3], uncond, cond, 5.0, opts, cfg_cache=cache, denoised_callback=lambda c, u, _h: (c, u))
    assert eval_log == [True, False, True]
    torch.testing.assert_close(out1, out0, atol=1e-4, rtol=1e-4)


def test_a_run_without_sampling_sigmas_keeps_the_warmup_and_the_cooldown(monkeypatch):
    """DDIM, PLMS and UniPC pass timesteps and publish no ``sampling_sigmas``."""

    monkeypatch.setenv("REMI_ADAPTIVE_CFG_CACHE", "1")
    cache = acfg.new_run_cache(20)
    x = torch.randn(1, 4, 8, 8)
    cond, uncond = [{"cross_attn": torch.zeros(1, 4, 8)}], [{"cross_attn": torch.zeros(1, 4, 8)}]
    skipped = []
    for step, timestep in enumerate(range(951, 0, -50)):
        _, token = cache.before_eval(cond, uncond, x, torch.tensor([timestep]), 5.0, {"transformer_options": {}})
        cache.after_eval(x + 1.0, x, token)
        if token.skipped:
            skipped.append(step)
    assert skipped == [6, 7, 9, 10, 12, 13, 15, 16]


@pytest.mark.parametrize("interrupted", [False, True])
def test_each_run_has_its_own_cache_and_releases_it(webui, monkeypatch, interrupted):
    from modules import sd_samplers_common

    monkeypatch.setenv("REMI_ADAPTIVE_CFG_CACHE", "1")
    monkeypatch.setattr(sd_samplers_common, "state", SimpleNamespace(current_latent=None))
    sampler = sd_samplers_common.Sampler("euler")
    sampler.config = SimpleNamespace(total_steps=lambda steps: steps)
    sampler.model_wrap_cfg = SimpleNamespace(cfg_cache=None)
    sampler.p = SimpleNamespace(extra_generation_params={})
    seen = []

    def run():
        seen.append(cache := sampler.model_wrap_cfg.cfg_cache)
        cache.total_steps_seen, cache.uncond_skipped = 4, 2 * (len(seen) - 1)
        if interrupted:
            raise sd_samplers_common.InterruptedException

    for _ in range(2):
        sampler.launch_sampling(4, run)
        assert sampler.model_wrap_cfg.cfg_cache is None
        assert sampler.p.extra_generation_params == ({} if len(seen) == 1 else {"Adaptive CFG cache": "2/4 steps"})
    assert isinstance(seen[0], acfg.AdaptiveCFGCache) and seen[0] is not seen[1]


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

    cfg = acfg.AdaptiveCFGCacheConfig(warmup_ratio=0.0, warmup_steps=1, cooldown_steps=0, max_consecutive=3, drift_thresh=0.5)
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
    with patch.object(acfg, "_snapshot_sig", side_effect=RuntimeError("OOM")), pytest.raises(RuntimeError, match="OOM"):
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
        inf_cache = acfg.AdaptiveCFGCache(acfg.AdaptiveCFGCacheConfig(warmup_ratio=0.0, warmup_steps=1, cooldown_steps=0, max_consecutive=3, drift_thresh=0.5))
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

    # Timestep-bounded conditioning bypasses caching cleanly
    c_timed = [{"c": torch.randn(1, 4, 8), "timestep_start": 0.5}]
    u_arg3, tok3 = cache.before_eval(c_timed, u1_b, x, sigmas[2:3], 5.0, opts)
    assert u_arg3 is u1_b and tok3 is None


def test_serve_traced_emits_adaptive_cfg_telemetry_for_skipped_and_zero_skip_runs(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path

    perf_dir = Path(__file__).resolve().parents[1] / "tools" / "perf"
    trace_path = tmp_path / "trace.jsonl"
    monkeypatch.setenv("REMI_PERF_TRACE", str(trace_path))
    monkeypatch.setenv("REMI_PERF_STAGES", "1")
    spec = importlib.util.spec_from_file_location("remi_traced_acfg_test", perf_dir / "serve_traced.py")
    traced = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(traced)
    try:
        fake_acfg = SimpleNamespace(new_run_cache=acfg.new_run_cache)
        traced._patch_adaptive_cfg(fake_acfg)

        def make_processing(steps_seen: int, skipped: int):
            def process_images(p):
                cache = fake_acfg.new_run_cache(steps_seen)
                if cache is not None:
                    cache.total_steps_seen = steps_seen
                    cache.uncond_skipped = skipped
                return p

            module = SimpleNamespace(__name__="modules.processing", process_images=process_images)
            monkeypatch.setitem(traced.STAGES, "modules.processing", ())
            traced._patch_stages(module)
            return module

        # 1. Skipped run: REMI_ADAPTIVE_CFG_CACHE=1 with uncond_skipped > 0
        monkeypatch.setenv("REMI_ADAPTIVE_CFG_CACHE", "1")
        make_processing(20, 6).process_images("p1")

        # 2. Zero-skip run: REMI_ADAPTIVE_CFG_CACHE=1 with uncond_skipped == 0 (still emitted!)
        make_processing(20, 0).process_images("p2")

        # 3. Default-off run: REMI_ADAPTIVE_CFG_CACHE unset -> adaptive_cfg omitted
        monkeypatch.delenv("REMI_ADAPTIVE_CFG_CACHE", raising=False)
        make_processing(20, 0).process_images("p3")

        records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if '"stages"' in line]
        assert len(records) == 3
        assert records[0]["adaptive_cfg"] == {"total_steps": 20, "uncond_skipped": 6, "skip_ratio": 0.3}
        assert records[1]["adaptive_cfg"] == {"total_steps": 20, "uncond_skipped": 0, "skip_ratio": 0.0}
        assert "adaptive_cfg" not in records[2]
    finally:
        traced._out.close()


def test_bench_draw_and_report_propagate_adaptive_cfg_metrics(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path

    from PIL import Image

    perf_dir = Path(__file__).resolve().parents[1] / "tools" / "perf"
    spec = importlib.util.spec_from_file_location("remi_bench_acfg_test", perf_dir / "bench_models.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    model = tmp_path / "anima.safetensors"
    model.write_bytes(b"weights")
    plan = {
        "options": {"sd_model_checkpoint": model.name},
        "request": {"steps": 20, "cfg_scale": 4.0},
        "prompts": [{"id": "anime", "prompt": "a cat"}],
        "seeds": [1001],
        "rounds": 1,
        "variants": {
            "baseline": {"args": ["--ckpt-dirs", str(tmp_path)], "env": {"REMI_ADAPTIVE_CFG_CACHE": "0"}},
            "adaptive_cfg_on": {"args": ["--ckpt-dirs", str(tmp_path)], "env": {"REMI_ADAPTIVE_CFG_CACHE": "1"}},
            "adaptive_cfg_zero": {"args": ["--ckpt-dirs", str(tmp_path)], "env": {"REMI_ADAPTIVE_CFG_CACHE": "1", "EXTRA": "1"}},
        },
    }

    class Server:
        def __init__(self, python, port, data_dir, *args, env, launcher):
            self.variant = data_dir.name
            self.trace = Path(env["REMI_PERF_TRACE"])

        def wait_ready(self, timeout):
            return True

        def request(self, method, req_path, body, timeout):
            if req_path.endswith(("options", "models/reload")):
                return {"ok": True, "message": model.name}
            rec = {"e": "stages", "total": 2.0, "stages": {"dit": 1.8}, "dit_steps": [0.1], "peak_mb": 256}
            if self.variant == "adaptive_cfg_on":
                rec["adaptive_cfg"] = {"total_steps": 20, "uncond_skipped": 8, "skip_ratio": 0.4}
            elif self.variant == "adaptive_cfg_zero":
                rec["adaptive_cfg"] = {"total_steps": 20, "uncond_skipped": 0, "skip_ratio": 0.0}
            self.trace.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            return {"images": [bench.smoke_real.b64png(Image.new("RGB", (8, 8), "red"))], "info": json.dumps({"infotexts": ["Steps: 20"]})}

        def stop(self):
            pass

    monkeypatch.setattr(bench.smoke_real, "Server", Server)
    monkeypatch.setattr(bench, "_probe_server_env", lambda *a, **kw: dict.fromkeys(["python_version", "torch_version", "cuda_version", "device"]))
    out = tmp_path / "out"
    out.mkdir()
    bench.Bench(plan, out, "python", 7893, warmup_images=0).run()

    rows = bench.read_rows(out)
    by_var = {r["variant"]: r for r in rows}
    assert "adaptive_cfg" not in by_var["baseline"]
    assert by_var["adaptive_cfg_on"]["adaptive_cfg"] == {"total_steps": 20, "uncond_skipped": 8, "skip_ratio": 0.4}
    assert by_var["adaptive_cfg_zero"]["adaptive_cfg"] == {"total_steps": 20, "uncond_skipped": 0, "skip_ratio": 0.0}

    table = bench.report(plan, rows)
    assert "| Adaptive CFG skip |" in table
    assert "| 8/20 (40.0%) |" in table
    assert "| 0/20 (0.0%) |" in table
