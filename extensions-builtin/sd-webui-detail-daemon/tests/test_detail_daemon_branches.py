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


def _flow_sample(dd, sampling, mode, prediction_type="const", amount=0.5, share=1.0):
    """One step of a flow model (FlowOracle) at FLOW_SIGMA; the first model call's fade share
    (told_fade_share) is ``share``."""
    script = _script(dd, d1_active=True, d1_mode=mode, d1_amount=amount)
    p = _job(1, 7.0, prediction_type)
    script.process(p, *script.args)
    measure = dd.told_fade_share
    dd.told_fade_share = lambda run, args: share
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
        dd.told_fade_share = measure
        script.cleanup(p)


@pytest.mark.parametrize("mode", ["both", "cond", "uncond"])
def test_a_sigma_reading_flow_model_keeps_the_image_level_and_gets_noise_left_as_detail(dd, sampling, batched, mode):
    """A flow model that reads its noise level from the told sigma (fade share 1, Anima) gets its
    input scaled: positive amounts leave noise in the denoised image (the detail) and keep the
    image at its level. The told sigma alone faded it (Anima: + washed out, - burnt in)."""
    *_, a, b = _flow_sample(dd, sampling, mode, amount=0.5)
    assert a == pytest.approx(1.0, abs=1e-5)
    assert b > 1e-3
    *_, a, b = _flow_sample(dd, sampling, mode, amount=-0.5)
    assert a == pytest.approx(1.0, abs=1e-5)
    assert b < -1e-3


@pytest.mark.parametrize("mode", ["both", "cond", "uncond"])
def test_an_input_reading_flow_model_keeps_the_told_sigma_alone(dd, sampling, batched, mode):
    """A flow model that reads its noise from its input (fade share below FADE_SHARE_LIMIT: Lumina
    2, Flux, Z-Image) is told the sigma alone, which leaves it the noise as detail;
    scaled, its input looked as noisy to it as before and the daemon did nothing."""
    model, params, x, sigma, *_ = _flow_sample(dd, sampling, mode, share=dd.FADE_SHARE_LIMIT - 0.01)
    assert params.x is x and torch.equal(params.sigma, sigma)
    assert all(torch.equal(row, x[0]) for row in torch.cat(model.inputs))
    branch = UNCOND if mode == "uncond" else COND
    assert model.sigmas(branch)[0] != pytest.approx(FLOW_SIGMA)  # the told sigma, as on an SD model
    *_, a, b = _flow_sample(dd, sampling, mode, share=dd.FADE_SHARE_LIMIT + 0.01)
    assert a == pytest.approx(1.0, abs=1e-5) and b > 1e-3
    assert dd.is_flow_model(_job(1, 7.0, "const").sd_model) is True
    assert dd.is_flow_model(_job(1, 7.0, "epsilon").sd_model) is False
    assert dd.is_flow_model(_job(1, 7.0, "v_prediction").sd_model) is False
    assert dd.is_flow_model(None) is False


VAR = 0.7  # the toy SD model's data variance
SIGNAL = 2  # the toy images live in the first SIGNAL channels; the noise fills all of them


def _per_row(values, like):
    return values.reshape(-1, *([1] * (like.ndim - 1))).to(like)


def _signal(x):
    return torch.cat([x[:, :SIGNAL], torch.zeros_like(x[:, SIGNAL:])], dim=1)


def _sigma_reader(x, sigma):
    """A flow model that knows where images live and takes its noise level from the told sigma:
    the signal part of its input, at the told sigma's signal level ``1 - sigma`` (Anima)."""
    return _signal(x) / _per_row(1 - sigma, x).clamp(min=1e-3)


def _input_reader(x, sigma):
    """The same model, reading its noise level from its input (the noise outside the image's
    channels) instead of the told sigma (Lumina 2, Z-Image)."""
    seen = x[:, SIGNAL:].flatten(1).pow(2).mean(1).sqrt().clamp(max=0.999)
    return _sigma_reader(x, seen)


def _toy_call(reader, flow_sigma=0.5, seed=1):
    torch.manual_seed(seed)
    x0, noise = _signal(torch.randn(2, 4, 32, 32)), torch.randn(2, 4, 32, 32)
    sigma = torch.full((2,), flow_sigma)
    x = (1 - flow_sigma) * x0 + flow_sigma * noise
    return lambda args: reader(args["input"], args["timestep"]), {"input": x, "timestep": sigma, "c": {}, "cond_or_uncond": [COND, UNCOND]}


@pytest.mark.parametrize("flow_sigma", [0.3, 0.6, 0.92, 1.0])
def test_the_fade_share_tells_a_sigma_reader_from_an_input_reader(dd, flow_sigma):
    """told_fade_share on two models that differ only in where they read their noise level, from
    the sampler's own sigma: about 1 for the sigma reader, about 0 for the input reader, on either
    side of FADE_SHARE_LIMIT with margin (measured on a txt2img pass: Anima 0.84-0.89, Lumina 2,
    Flux and Z-Image 0.50-0.64)."""

    run, args = _toy_call(_sigma_reader, flow_sigma)
    calls = []
    share = dd.told_fade_share(lambda a: calls.append(a) or run(a), args)
    assert share > dd.FADE_SHARE_LIMIT + 0.2 and len(calls) == 3
    run, args = _toy_call(_input_reader, flow_sigma)
    assert dd.told_fade_share(run, args) < dd.FADE_SHARE_LIMIT - 0.4


def _image_shy_reader(start):
    """A sigma reader that reads its noise from its input instead when the input shows the image
    ``start`` (an input that correlates with it), as Anima 2B and Qwen-Image read lower when
    probed from the image an img2img pass starts from; from pure noise (told sigma 1) it predicts
    the mean image, as on the first call of a txt2img pass."""

    def reader(x, sigma):
        if bool((sigma >= 0.999).all()):
            return torch.zeros_like(x)
        shown = torch.nn.functional.cosine_similarity(x.flatten(1), start.flatten(1), dim=1)
        return _input_reader(x, sigma) if bool((shown > 0.2).all()) else _sigma_reader(x, sigma)

    return reader


@pytest.mark.parametrize("flow_sigma", [0.3, 0.45, 0.6])
def test_a_pass_from_an_image_measures_the_fade_share_of_its_txt2img_pass(dd, flow_sigma):
    """The probe starts from noise of its own, not the pass's latent: a pass that starts from an
    image (img2img at denoising strength 0.3-0.6) gets the decision of a txt2img pass, where
    probing from the start image read a sigma reader as an input reader (Anima 2B 0.70 at 0.3).
    The sampler's random state is left as it was."""

    torch.manual_seed(1)
    reader = _image_shy_reader(_signal(torch.randn(2, 4, 32, 32)))  # _toy_call's image at seed 1
    txt2img_run, txt2img_args = _toy_call(reader, 1.0)
    run, args = _toy_call(reader, flow_sigma)
    state = torch.random.get_rng_state()
    share = dd.told_fade_share(run, args)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert share > dd.FADE_SHARE_LIMIT + 0.2
    assert share == pytest.approx(dd.told_fade_share(txt2img_run, txt2img_args), abs=1e-6)


# told_fade_share measured on GPU by engine: on the first call of a txt2img pass from the sampler's
# noise (two seeds), then from the probe's own noise (seeds 0-3) on txt2img, img2img at denoising
# strength 0.3-0.9 and a 1.5x Hires pass, on a photo prompt and (Anima, Z-Image) a portrait one;
# with the mode a forced comparison of Detail Daemon at +-0.1 gave each.
MEASURED_SHARES = {
    "Anima": (True, (0.880, 0.890, 0.849, 0.928, 0.838, 0.878, 0.828)),
    "QwenImage": (True, (0.81, 0.84, 0.808, 0.864)),
    "ZImage": (False, (0.638, 0.641, 0.651, 0.649, 0.668, 0.655, 0.734, 0.722, 0.757, 0.740, 0.726)),
    "Flux": (False, (0.601, 0.613, 0.615, 0.639, 0.658, 0.787, 0.603, 0.719, 0.420, 0.295, 0.540, 0.394, 0.678)),
    "Lumina2": (False, (0.497, 0.528, 0.557, 0.523, 0.571, 0.500, 0.406, 0.678)),
}


def test_the_measured_flow_families_are_listed_with_their_measured_mode(dd):
    """No fade-share limit separates the measured families with margin (Z-Image read 0.76 on a
    portrait prompt, FLUX.1 dev 0.79 on a Hires pass, Qwen-Image 0.81), so each is listed with the
    mode the forced comparison gave it; the probe is left to families not measured."""
    assert {family: scaled for family, (scaled, _) in MEASURED_SHARES.items()} == dd.FLOW_FAMILY_SCALED
    told = max(max(shares) for scaled, shares in MEASURED_SHARES.values() if not scaled)
    scaled = min(min(shares) for scaled, shares in MEASURED_SHARES.values() if scaled)
    assert scaled - told < 0.03


def _family_model(family, prediction_type="const"):
    forge_objects = type("ForgeObjects", (), {"unet": Unet(prediction_type=prediction_type)})()
    return type(family, (), {"forge_objects": forge_objects})()


@pytest.mark.parametrize(("family", "reader", "scaled"), [("ZImage", _input_reader, False), ("Flux", _sigma_reader, False), ("Anima", _input_reader, True), ("QwenImage", _sigma_reader, True)])
def test_a_listed_flow_family_takes_its_mode_whatever_its_probe_would_read(dd, family, reader, scaled):
    """A listed family (FLOW_FAMILY_SCALED) gets its measured mode from the first call of every
    pass, without the probe's three calls, even where the probe would read the other side (Z-Image
    0.73 on a portrait prompt, scaled, where the daemon did nothing)."""

    p = _job(1, 7.0, "const")
    p.sd_model = _family_model(family)
    script = _script(dd, d1_active=True, d1_mode="both", d1_amount=0.5)
    script.process(p, *script.args)
    run, args = _toy_call(reader)
    seen = []

    def model_function(inp, ts, **_):
        seen.append(ts)
        return run({"input": inp, "timestep": ts})

    try:
        for calls in (1, 2):  # txt2img, then a Hires pass
            script.process_before_every_sampling(p, *script.args)
            wrapper = p.sd_model.forge_objects.unet.model_options["model_function_wrapper"]
            wrapper(model_function, args)
            assert len(seen) == calls and script.flow is scaled
    finally:
        script.cleanup(p)


def test_an_unlisted_flow_family_measures_its_mode(dd):
    assert dd.flow_family_scaled(_family_model("Chroma")) is None
    assert dd.flow_family_scaled(_job(1, 7.0, "const").sd_model) is None


def test_the_first_model_call_of_a_pass_measures_once_and_decides(dd):
    p = _job(1, 7.0, "const")
    script = _script(dd, d1_active=True, d1_mode="cond", d1_amount=0.5)
    script.process(p, *script.args)
    try:
        script.process_before_every_sampling(p, *script.args)
        wrapper = p.sd_model.forge_objects.unet.model_options["model_function_wrapper"]
        script.branch_scale = {COND: 0.8, UNCOND: 1.0}
        run, args = _toy_call(_sigma_reader)
        seen = []

        def model_function(inp, ts, **_):
            seen.append(ts.clone())
            return run({"input": inp, "timestep": ts})

        wrapper(model_function, args)
        assert len(seen) == 4 and script.flow is True  # three probe calls, then the call itself
        wrapper(model_function, args)
        assert len(seen) == 5
        script.process_before_every_sampling(p, *script.args)  # the next pass measures again
        wrapper = p.sd_model.forge_objects.unet.model_options["model_function_wrapper"]
        run, args = _toy_call(_input_reader)
        wrapper(model_function, args)
        assert len(seen) == 9 and script.flow is False
    finally:
        script.cleanup(p)


def test_the_probe_calls_bypass_the_wrappers_it_replaced(dd):
    """A wrapper installed before the daemon's (Anima Guidance's zero-init steps, Spectrum's step
    count) sees each model call once, not the measurement's three probe calls at other sigmas."""
    p = _job(1, 7.0, "const")
    outer = []

    def previous(model_function, args):
        outer.append(float(args["timestep"][0]))
        return model_function(args["input"], args["timestep"], **args["c"])

    p.sd_model.forge_objects.unet.set_model_unet_function_wrapper(previous)
    script = _script(dd, d1_active=True, d1_mode="cond", d1_amount=0.5)
    script.process(p, *script.args)
    try:
        script.process_before_every_sampling(p, *script.args)
        wrapper = p.sd_model.forge_objects.unet.model_options["model_function_wrapper"]
        script.branch_scale = {COND: 0.8, UNCOND: 1.0}
        run, args = _toy_call(_sigma_reader)
        seen = []

        def model_function(inp, ts, **_):
            seen.append(ts.clone())
            return run({"input": inp, "timestep": ts})

        wrapper(model_function, args)
        assert len(seen) == 4 and script.flow is True
        assert len(outer) == 1  # the call itself, not the probes at sigma 0.6 / 0.54
    finally:
        script.cleanup(p)


def _sd_denoiser(y, sigma_ve):
    """The best denoiser of Gaussian data under VE noise: ``y = x0 + sigma * noise``."""
    return y * (VAR / (VAR + _per_row(sigma_ve, y) ** 2))


def _flow_from_sd(x, sigma):
    """The SD model as a rectified flow: ``x = (1 - sigma) * x0 + sigma * noise`` is ``(1 - sigma)``
    times the SD latent at ``sigma / (1 - sigma)``, and the model sees it unscaled."""
    return _sd_denoiser(x / _per_row(1 - sigma, x), sigma / (1 - sigma))


@pytest.mark.parametrize("factor", [0.8, 1.25])
def test_the_scaled_input_gives_a_flow_model_what_the_daemon_gives_an_sd_model(dd, factor):
    """What scaling the input does: told ``factor`` times its noise-to-signal ratio, an SD model
    denoises ``x0 + sigma * noise`` as if it had ``factor * sigma`` of noise; through the wrapper
    the flow model built from it gives that same image. The told sigma alone gives another one."""

    torch.manual_seed(1)
    sigma_ve = torch.tensor([1.5])
    y = torch.randn(1, 4, 8, 8) * VAR**0.5 + sigma_ve.reshape(-1, 1, 1, 1) * torch.randn(1, 4, 8, 8)
    sd_daemon = _sd_denoiser(y, factor * sigma_ve)
    sigma = sigma_ve / (1 + sigma_ve)  # the flow sigma of that noise-to-signal ratio
    x = y * (1 - sigma)
    wrapper = dd.branch_sigma_wrapper(None, lambda: {COND: factor, UNCOND: factor}, lambda: True)
    denoised = wrapper(lambda inp, ts, **_: _flow_from_sd(inp, ts), {"input": x, "timestep": sigma, "c": {}, "cond_or_uncond": [COND]})
    torch.testing.assert_close(denoised, sd_daemon)  # the flow x0 is the SD x0: both are the image
    told_alone = _flow_from_sd(x, sigma * factor)
    assert (told_alone - sd_daemon).abs().max() > 1e-2


def test_the_old_told_sigma_alone_faded_the_image_of_a_flow_model(dd, sampling, batched):
    """What happened before: the told sigma without the input scaled (as an eps model is told it)."""
    *_, a, b = _flow_sample(dd, sampling, "both", prediction_type="epsilon")
    assert a < 0.95 and b > 0  # the image faded


def test_flow_modes_scale_their_rows_in_the_model_calls(dd, sampling, batched):
    """On a flow model every mode tells its rows in the model call, after the call has measured
    the fade share; ``both`` leaves the sampler's sigma and latent alone there."""
    for mode in ("both", "cond"):
        model, params, x, _sigma, *_ = _flow_sample(dd, sampling, mode)
        assert params.x is x and params.sigma.tolist() == pytest.approx([FLOW_SIGMA])
        told = model.sigmas(COND)[-1]
        assert told < FLOW_SIGMA
        if mode == "both":
            assert model.sigmas(UNCOND)[-1] == pytest.approx(told)
        else:
            assert model.sigmas(UNCOND)[-1] == pytest.approx(FLOW_SIGMA)
        inputs = torch.cat(model.inputs)
        rows = [branch for call in model.calls for branch, _ in call]
        for row, branch in zip(inputs, rows, strict=True):
            want = x[0] * (1 - told) / (1 - FLOW_SIGMA) if branch == COND or mode == "both" else x[0]
            torch.testing.assert_close(row, want)


def _freefuse_runtime():
    """FreeFuse's runtime, loaded from its extension's own path as its tests do."""
    import sys
    from pathlib import Path

    path = str(Path(__file__).parents[2] / "sd_forge_anima_freefuse")
    if path not in sys.path:
        sys.path.insert(0, path)
    from lib_anima_freefuse import runtime

    return runtime


def _freefuse_collect(dd, with_daemon):
    """One model call at FreeFuse's collect step (0) through its collect-block cross-attention,
    with Detail Daemon measuring the fade share on it or not; the mask samples FreeFuse took."""
    runtime = _freefuse_runtime()
    state = runtime.AnimaFreeFuseState(
        adapters=[runtime.AdapterSpec("A", "cat", "cat")], token_positions={"A": [0]}, background_positions=[1],
        collect_step=0, collect_block=0, top_k_ratio=0.25, temperature=1.0, bg_scale=1.0, balance_iterations=1,
        feather=0, routing_strength=1.0, routing_end=1.0, bias_scale=0.0, positive_bias=0.0, bias_blocks=set(),
    )  # fmt: skip
    state.grid_height = state.grid_width = 4
    state.begin_collect()
    torch.manual_seed(3)
    context = torch.randn(2, 3, 1, 4)

    class CrossAttention(torch.nn.Module):
        def compute_attention(self, q, k, v, transformer_options=None, mask=None):
            return v.mean(dim=1, keepdim=True).expand_as(q)

        def forward(self, x, context=None, rope_emb=None, transformer_options=None):
            q = x.unsqueeze(2)
            return self.compute_attention(q, context, context, transformer_options=transformer_options).squeeze(2)

    module = CrossAttention()
    cross = runtime._make_cross_attention_forward(module.forward, module, state, 0)
    run, args = _toy_call(_sigma_reader)
    args = {**args, "input": args["input"][:, :, :4, :4], "c": {"transformer_options": {"cond_or_uncond": [COND, UNCOND]}}}

    def model_function(inp, ts, transformer_options=None, **_):
        cross(inp.flatten(2).transpose(1, 2), context=context, transformer_options=transformer_options)
        return run({"input": inp, "timestep": ts})

    if with_daemon:
        p = _job(1, 7.0, "const")
        script = _script(dd, d1_active=True, d1_mode="cond", d1_amount=0.5)
        script.process(p, *script.args)
        try:
            script.process_before_every_sampling(p, *script.args)
            script.branch_scale = {COND: 1.0, UNCOND: 1.0}
            p.sd_model.forge_objects.unet.model_options["model_function_wrapper"](model_function, args)
            assert getattr(script, "fade_share", None) is not None  # it measured on this call
        finally:
            script.cleanup(p)
    else:
        model_function(args["input"], args["timestep"], **args["c"])
    return state.background_samples, state.similarity_samples["A"]


def test_freefuse_collects_its_masks_from_the_real_call_alone(dd):
    """Detail Daemon's fade-share probe runs three extra forwards on the first model call of a
    pass, inside the module patches of the wrappers around it: FreeFuse's collect pass (collect
    step 0) takes its mask samples from the sampler's call alone, as without the daemon."""
    background, samples = _freefuse_collect(dd, with_daemon=True)
    alone_background, alone_samples = _freefuse_collect(dd, with_daemon=False)
    assert len(background) == len(samples) == 1
    assert torch.equal(background[0], alone_background[0]) and torch.equal(samples[0], alone_samples[0])
