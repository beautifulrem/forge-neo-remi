"""Detail Daemon's ``cond`` / ``uncond`` modes on Forge's sampler: each scales the sigma of its own
branch's rows only, whether ``calc_cond_uncond_batch`` batches cond and uncond in one model call or
runs them as separate calls (MPS / CPU), and with CFG 1 (no uncond); ``both`` is unchanged."""

import pytest
import torch
from detail_daemon_testlib import load_detail_daemon

from remi import ui
from remi.testing import webui_state

COND, UNCOND = 0, 1
STEP, STEPS, SIGMA = 5, 10, 2.0


@pytest.fixture(scope="module")
def dd():
    with webui_state():
        yield load_detail_daemon()


@pytest.fixture
def sampling(dd):
    from backend.sampling import sampling_function

    return sampling_function


@pytest.fixture(params=[True, False], ids=["batched", "split"])
def batched(request, sampling, monkeypatch):
    """Batched: cond and uncond share one model call (CUDA with room); split: one call each (MPS, CPU)."""
    from backend import memory_management

    monkeypatch.setattr(sampling, "merges_by_free_memory", lambda device: request.param)
    monkeypatch.setattr(memory_management, "get_free_memory", lambda *args, **kwargs: 1 << 40)
    return request.param


class StubModel:
    """Records the sigma each row of each model call sees, per branch."""

    def __init__(self):
        self.calls = []

    def memory_required(self, shape):
        return 0

    def apply_model(self, x, t, transformer_options=None, **kwargs):
        branches = list(transformer_options["cond_or_uncond"])
        rows = t.shape[0] // len(branches)
        self.calls.append([(branch, t[i * rows : (i + 1) * rows].tolist()) for i, branch in enumerate(branches)])
        return torch.zeros_like(x)

    def sigmas(self, branch):
        return [sigma for call in self.calls for b, rows in call if b == branch for sigma in rows]


class Unet:
    def __init__(self, model_options=None):
        self.model_options = model_options or {}

    def clone(self):
        return Unet({**self.model_options})

    def set_model_unet_function_wrapper(self, wrapper):
        self.model_options["model_function_wrapper"] = wrapper


def _job(batch_size, cfg_scale=7.0):
    forge_objects = type("ForgeObjects", (), {"unet": Unet()})()
    sd_model = type("SdModel", (), {"forge_objects": forge_objects})()
    return type("P", (), {"sampler_name": "Euler", "cfg_scale": cfg_scale, "hr_cfg": cfg_scale, "batch_size": batch_size, "extra_generation_params": {}, "sd_model": sd_model})()


def _script(dd, **values):
    script = dd.Script()
    script.is_img2img = False
    script.layout = ui.ScriptLayout(script.params(False), owner="detail_daemon", order=script.param_order)
    script.args = script.layout.values_to_args({"enabled": True, **values})
    return script


def _cond(batch_size):
    from backend.sampling.condition import Condition

    return [{"model_conds": {"c_crossattn": Condition(torch.zeros(batch_size, 4, 8))}}]


def _sample(dd, sampling, mode, batch_size=1, cfg_scale=7.0, previous=None, **daemon):
    """One sampling step through the host: the denoiser callback, then Forge's CFG function."""
    script = _script(dd, d1_active=True, d1_mode=mode, d1_amount=0.5, **daemon)
    p = _job(batch_size, cfg_scale)
    if previous is not None:
        p.sd_model.forge_objects.unet.set_model_unet_function_wrapper(previous)
    script.process(p, *script.args)
    try:
        script.process_before_every_sampling(p, *script.args)
        params = type("Params", (), {})()
        params.sigma = torch.full((batch_size,), SIGMA)
        params.sampling_step, params.total_sampling_steps = STEP, STEPS
        params.denoiser = type("Denoiser", (), {"p": p, "step": STEP, "total_steps": STEPS, "steps": STEPS})()
        script.denoiser_callback(params)
        model = StubModel()
        x = torch.zeros(batch_size, 4, 8, 8)
        options = p.sd_model.forge_objects.unet.model_options
        sampling.sampling_function_inner(model, x, params.sigma, _cond(batch_size), _cond(batch_size), cfg_scale, options)
        multiplier = script.make_schedule(STEPS, **script.daemon_data[0]["schedule_params"])[STEP] * 0.1
        return model, multiplier, p
    finally:
        script.cleanup(p)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_cond_scales_only_the_cond_rows(dd, sampling, batched, batch_size):
    model, m, _ = _sample(dd, sampling, "cond", batch_size)
    assert len(model.calls) == (1 if batched else 2)
    assert model.sigmas(COND) == pytest.approx([SIGMA * (1 - m)] * batch_size)
    assert model.sigmas(UNCOND) == pytest.approx([SIGMA] * batch_size)
    assert m > 0


@pytest.mark.parametrize("batch_size", [1, 2])
def test_uncond_scales_only_the_uncond_rows(dd, sampling, batched, batch_size):
    model, m, _ = _sample(dd, sampling, "uncond", batch_size)
    assert len(model.calls) == (1 if batched else 2)
    assert model.sigmas(COND) == pytest.approx([SIGMA] * batch_size)
    assert model.sigmas(UNCOND) == pytest.approx([SIGMA * (1 + m)] * batch_size)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_both_scales_every_row_as_before(dd, sampling, batched, batch_size):
    model, m, p = _sample(dd, sampling, "both", batch_size)
    # no model wrapper: the adjustment stays on the step's sigma (amount x CFG), as before
    assert "model_function_wrapper" not in p.sd_model.forge_objects.unet.model_options
    assert model.sigmas(COND) == pytest.approx([SIGMA * (1 - m * 7.0)] * batch_size)
    assert model.sigmas(UNCOND) == pytest.approx([SIGMA * (1 - m * 7.0)] * batch_size)


@pytest.mark.parametrize("mode, cond_factor", [("cond", lambda m: 1 - m), ("uncond", lambda m: 1), ("both", lambda m: 1 - m)])
def test_cfg_1_has_no_uncond_branch(dd, sampling, batched, mode, cond_factor):
    """With CFG 1 Forge skips the uncond: ``uncond`` has nothing to act on, ``cond`` and ``both`` scale the cond."""
    model, m, _ = _sample(dd, sampling, mode, cfg_scale=1.0)
    assert len(model.calls) == 1
    assert model.sigmas(UNCOND) == []
    assert model.sigmas(COND) == pytest.approx([SIGMA * cond_factor(m)])


def test_the_wrapper_keeps_the_previous_one(dd, sampling, batched):
    seen = []

    def previous(model_function, args):
        seen.append(args["timestep"].tolist())
        return model_function(args["input"], args["timestep"], **args["c"])

    model, m, p = _sample(dd, sampling, "cond", previous=previous)
    wrapper = p.sd_model.forge_objects.unet.model_options["model_function_wrapper"]
    assert wrapper is not previous and not wrapper.__spectrum_cache_safe__
    assert len(seen) == len(model.calls)
    assert model.sigmas(COND) == pytest.approx([SIGMA * (1 - m)])


def test_a_daemon_outside_its_pass_leaves_the_rows(dd, sampling, batched):
    """A Hires. fix daemon does not act on the first pass."""
    model, _, _ = _sample(dd, sampling, "cond", d1_hires=True)
    assert model.sigmas(COND) == pytest.approx([SIGMA])
    assert model.sigmas(UNCOND) == pytest.approx([SIGMA])


def test_branch_modes_combine(dd, sampling, batched):
    script = _script(dd, d1_active=True, d1_mode="cond", d1_amount=0.5, d2_active=True, d2_mode="uncond", d2_amount=0.5)
    p = _job(1)
    script.process(p, *script.args)
    try:
        script.process_before_every_sampling(p, *script.args)
        params = type("Params", (), {})()
        params.sigma = torch.full((1,), SIGMA)
        params.sampling_step, params.total_sampling_steps = STEP, STEPS
        params.denoiser = type("Denoiser", (), {"p": p, "step": STEP, "total_steps": STEPS, "steps": STEPS})()
        script.denoiser_callback(params)
        model = StubModel()
        sampling.sampling_function_inner(model, torch.zeros(1, 4, 8, 8), params.sigma, _cond(1), _cond(1), 7.0, p.sd_model.forge_objects.unet.model_options)
        m = script.make_schedule(STEPS, **script.daemon_data[0]["schedule_params"])[STEP] * 0.1
        assert model.sigmas(COND) == pytest.approx([SIGMA * (1 - m)])
        assert model.sigmas(UNCOND) == pytest.approx([SIGMA * (1 + m)])
        assert params.sigma.tolist() == [SIGMA]
    finally:
        script.cleanup(p)
