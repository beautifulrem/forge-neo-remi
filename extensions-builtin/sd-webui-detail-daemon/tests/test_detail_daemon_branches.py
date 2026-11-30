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
    def __init__(self, model_options=None, prediction_type="epsilon"):
        self.model_options = model_options or {}
        self.model = type("Model", (), {"predictor": type("Predictor", (), {"prediction_type": prediction_type})()})()

    def clone(self):
        return Unet({**self.model_options}, self.model.predictor.prediction_type)

    def set_model_unet_function_wrapper(self, wrapper):
        self.model_options["model_function_wrapper"] = wrapper


def _job(batch_size, cfg_scale=7.0, prediction_type="epsilon", anima=False):
    forge_objects = type("ForgeObjects", (), {"unet": Unet(prediction_type=prediction_type)})()
    sd_model = type("SdModel", (), {"forge_objects": forge_objects, "is_anima_engine": anima})()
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


# ---- Anima, a rectified-flow model: x = (1 - sigma) * x0 + sigma * noise

FLOW_SIGMA = 0.6


def test_flow_told_sigma_scales_the_noise_to_signal_ratio_and_matches_the_signal_level(dd):
    sigma = torch.tensor([0.0, 0.3, 0.6, 0.95, 1.0])
    for factor in (0.5, 1.0, 1.5):
        told, scale = dd.flow_told_sigma(sigma, torch.full_like(sigma, factor))
        torch.testing.assert_close(scale * (1 - sigma), 1 - told)  # the input's signal level is the told sigma's
        inside = sigma < 1
        torch.testing.assert_close((told / (1 - told))[inside], factor * (sigma / (1 - sigma))[inside])
        assert torch.isfinite(told).all() and torch.isfinite(scale).all()
    told, scale = dd.flow_told_sigma(sigma, torch.ones_like(sigma))
    torch.testing.assert_close(told, sigma)
    torch.testing.assert_close(scale, torch.ones_like(sigma))
    told, scale = dd.flow_told_sigma(torch.tensor([0.6]), torch.tensor([-0.4]))  # past zero: no noise left
    assert told.tolist() == [0.0] and scale.tolist() == pytest.approx([1 / 0.4])


class FlowOracle(StubModel):
    """A flow model that predicts the velocity ``noise - x0`` of the image and the noise the
    latent was made of, whatever sigma it is told; returns the denoised image as Forge's const
    predictor computes it, ``input - told sigma * velocity``."""

    def __init__(self, x0, noise):
        super().__init__()
        self.x0, self.noise, self.inputs = x0, noise, []

    def apply_model(self, x, t, transformer_options=None, **kwargs):
        super().apply_model(x, t, transformer_options)
        self.inputs.append(x.clone())
        return x - t.reshape(-1, 1, 1, 1) * (self.noise - self.x0)


def _flow_sample(dd, sampling, mode, prediction_type="const", amount=0.5, anima=True):
    script = _script(dd, d1_active=True, d1_mode=mode, d1_amount=amount)
    p = _job(1, 7.0, prediction_type, anima)
    script.process(p, *script.args)
    try:
        script.process_before_every_sampling(p, *script.args)
        torch.manual_seed(0)
        x0, noise = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
        params = type("Params", (), {})()
        params.x = x = (1 - FLOW_SIGMA) * x0 + FLOW_SIGMA * noise
        params.sigma = sigma = torch.full((1,), FLOW_SIGMA)
        params.sampling_step, params.total_sampling_steps = STEP, STEPS
        params.denoiser = type("Denoiser", (), {"p": p, "step": STEP, "total_steps": STEPS, "steps": STEPS})()
        script.denoiser_callback(params)
        model = FlowOracle(x0, noise)
        options = p.sd_model.forge_objects.unet.model_options
        denoised = sampling.sampling_function_inner(model, params.x, params.sigma, _cond(1), _cond(1), 7.0, options)
        # the denoised image as x0 * a + noise * b
        basis = torch.stack([x0.flatten(), noise.flatten()], dim=1).double()
        a, b = torch.linalg.lstsq(basis, denoised.flatten().double().unsqueeze(1)).solution.flatten().tolist()
        return model, params, x, sigma, a, b
    finally:
        script.cleanup(p)


@pytest.mark.parametrize("mode", ["both", "cond", "uncond"])
def test_flow_models_keep_the_image_level_and_get_noise_left_as_detail(dd, sampling, batched, mode):
    """Positive amounts leave noise in the denoised image (the detail) and keep the image at its
    level. Before, the told sigma alone also faded the image on a flow model (Anima: + washed out,
    - burnt in), the opposite of an SD model."""
    *_, a, b = _flow_sample(dd, sampling, mode, amount=0.5)
    assert a == pytest.approx(1.0, abs=1e-5)
    assert b > 1e-3
    *_, a, b = _flow_sample(dd, sampling, mode, amount=-0.5)
    assert a == pytest.approx(1.0, abs=1e-5)
    assert b < -1e-3


@pytest.mark.parametrize("mode", ["both", "cond", "uncond"])
def test_other_flow_models_keep_the_told_sigma_alone(dd, sampling, batched, mode):
    """Lumina 2 (rectified flow, not Anima) got + as more detail from the told sigma alone; the
    scaled input took the daemon's effect away there, so only Anima's input is scaled."""
    model, params, x, _sigma, *_ = _flow_sample(dd, sampling, mode, anima=False)
    assert params.x is x
    assert all(torch.equal(row, x[0]) for row in torch.cat(model.inputs))
    branch = UNCOND if mode == "uncond" else COND
    assert model.sigmas(branch) != pytest.approx([FLOW_SIGMA])  # the told sigma, as on an SD model
    if mode == "both":
        assert model.sigmas(COND) == model.sigmas(UNCOND) == pytest.approx(params.sigma.tolist())
    assert dd.scales_flow_input(_job(1, 7.0, "const", anima=False).sd_model) is False
    assert dd.scales_flow_input(_job(1, 7.0, "const", anima=True).sd_model) is True
    assert dd.scales_flow_input(_job(1, 7.0, "epsilon", anima=True).sd_model) is False


def test_the_old_told_sigma_alone_faded_the_image_of_a_flow_model(dd, sampling, batched):
    """What happened before: the told sigma without the input scaled (as an eps model is told it)."""
    *_, a, b = _flow_sample(dd, sampling, "both", prediction_type="epsilon")
    assert a < 0.95 and b > 0  # the image faded


def test_flow_both_scales_the_input_into_a_new_tensor_and_branch_modes_scale_their_rows_only(dd, sampling, batched):
    model, params, x, sigma, *_ = _flow_sample(dd, sampling, "both")
    assert params.x is not x and params.sigma is not sigma and torch.equal(sigma, torch.full((1,), FLOW_SIGMA))
    scale = (params.x / x).mean()
    torch.testing.assert_close(params.x, x * scale)
    assert float(scale) > 1 and float(params.sigma) < FLOW_SIGMA
    assert model.sigmas(COND) == model.sigmas(UNCOND) == pytest.approx([float(params.sigma)])

    model, params, x, sigma, *_ = _flow_sample(dd, sampling, "cond")
    assert params.x is x and params.sigma.tolist() == pytest.approx([FLOW_SIGMA])  # the wrapper scales the rows
    told = model.sigmas(COND)[0]
    assert told < FLOW_SIGMA and model.sigmas(UNCOND) == pytest.approx([FLOW_SIGMA])
    inputs = torch.cat(model.inputs)
    rows = [branch for call in model.calls for branch, _ in call]
    for row, branch in zip(inputs, rows, strict=True):
        want = x[0] * (1 - told) / (1 - FLOW_SIGMA) if branch == COND else x[0]
        torch.testing.assert_close(row, want)
