"""``on_cfg_denoised`` and ``on_list_optimizers`` run, as extension-guide.md
promises for ``on_cfg_*`` and the other non-UI ``script_callbacks``.

``on_cfg_denoised`` runs where A1111 ran it: the model has denoised the cond
and uncond rows (``CFGDenoisedParams.x``: cond rows, then uncond rows), CFG has
not combined them yet. Driven through the real ``CFGDenoiser.forward`` and
``sampling_function``; only the model call (``calc_cond_uncond_batch``) is a
stand-in."""

from types import SimpleNamespace

import pytest
import torch

STEPS = 3


@pytest.fixture
def callbacks(webui):
    """Registers callbacks for one test (removed after it)."""

    from modules import script_callbacks

    added = []

    def register(category, function):
        getattr(script_callbacks, f"on_{category}")(function, name="test")
        added.append((script_callbacks.callback_map[f"callbacks_{category}"], function))

    yield register
    for registered, function in added:
        registered[:] = [callback for callback in registered if callback.callback is not function]
    script_callbacks.ordered_callbacks_map.clear()


class _Denoiser:
    """A k-diffusion ``CFGDenoiser`` over a stand-in model."""

    def __new__(cls, batch):
        from modules import sd_samplers_cfg_denoiser

        class Denoiser(sd_samplers_cfg_denoiser.CFGDenoiser):
            @property
            def inner_model(self):
                return self.model_wrap

        unet = SimpleNamespace(model=object(), controlnet_linked_list=None, extra_concat_condition=None, model_options={})
        denoiser = Denoiser(SimpleNamespace(sampler_extra_args={}))
        denoiser.model_wrap = SimpleNamespace(inner_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet), is_inpaint=False))
        denoiser.total_steps = STEPS
        denoiser.p = SimpleNamespace(seeds=[1] * batch, is_hr_pass=False, refiner_switch_at=None, extra_generation_params={}, scripts=None)
        return denoiser


def _conds(batch):
    from modules import prompt_parser

    cond = prompt_parser.MulticondLearnedConditioning(shape=(batch,), batch=[[prompt_parser.ComposableScheduledPromptConditioning([prompt_parser.ScheduledPromptConditioning(STEPS, torch.ones(2, 4))])] for _ in range(batch)])
    uncond = [[prompt_parser.ScheduledPromptConditioning(STEPS, torch.zeros(2, 4))] for _ in range(batch)]
    return cond, uncond


@pytest.fixture
def model(webui, monkeypatch):
    """The model's predictions: 3 for the cond rows, 1 for the uncond ones."""

    from backend.sampling import sampling_function
    from modules import sd_samplers_cfg_denoiser, sd_samplers_common, shared

    state = SimpleNamespace(interrupted=False, skipped=False, sampling_step=0, sampling_steps=STEPS)
    for module in (shared, sd_samplers_cfg_denoiser):
        monkeypatch.setattr(module, "state", state)
    monkeypatch.setattr(sd_samplers_common, "store_latent", lambda latent: None)

    calls = []

    def predict(model, cond, uncond, x, timestep, model_options):
        calls.append(uncond is not None)
        return torch.full_like(x, 3.0), torch.full_like(x, 1.0) if uncond is not None else torch.zeros_like(x)

    monkeypatch.setattr(sampling_function, "calc_cond_uncond_batch", predict)
    return calls


def _sample(denoiser, batch, cond_scale):
    from modules import shared

    cond, uncond = _conds(batch)
    results = []
    for step in range(STEPS):
        shared.state.sampling_step = step
        x = torch.zeros(batch, 4, 2, 2)
        results.append(denoiser(x, torch.full((batch,), 1.0), uncond=uncond, cond=cond, cond_scale=cond_scale, s_min_uncond=0.0, image_cond=None))
    return results


@pytest.mark.parametrize("batch", [1, 2])
def test_cfg_denoised_runs_once_per_denoiser_call_between_the_model_and_cfg(callbacks, model, batch):
    seen, denoiser_calls = [], []
    callbacks("cfg_denoiser", lambda params: denoiser_calls.append(params.sampling_step))
    callbacks("cfg_denoised", lambda params: seen.append((params.x.clone(), params.sampling_step, params.total_sampling_steps, params.inner_model)))
    denoiser = _Denoiser(batch)

    results = _sample(denoiser, batch, cond_scale=5.0)

    assert [step for _x, step, _total, _model in seen] == denoiser_calls == list(range(STEPS))
    for x, _step, total, inner_model in seen:
        assert total == STEPS and inner_model is denoiser.inner_model
        # A1111's x_out: the cond rows (3), then the uncond rows (1), before CFG combines them
        assert x.shape == (2 * batch, 4, 2, 2)
        assert torch.equal(x[:batch], torch.full((batch, 4, 2, 2), 3.0)) and torch.equal(x[batch:], torch.full((batch, 4, 2, 2), 1.0))
    assert all(torch.allclose(result, torch.full_like(result, 1 + (3 - 1) * 5.0)) for result in results)


def test_cfg_denoised_changes_what_cfg_combines(callbacks, model):
    def in_place(params):
        params.x[1:] = 2.0  # the uncond row

    callbacks("cfg_denoised", in_place)
    (result, *_rest) = _sample(_Denoiser(1), 1, cond_scale=5.0)
    assert torch.allclose(result, torch.full_like(result, 2 + (3 - 2) * 5.0))


def test_cfg_denoised_may_replace_x(callbacks, model):
    callbacks("cfg_denoised", lambda params: setattr(params, "x", torch.cat([params.x[:1] * 0 + 4.0, params.x[1:]])))
    (result, *_rest) = _sample(_Denoiser(1), 1, cond_scale=2.0)
    assert torch.allclose(result, torch.full_like(result, 1 + (4 - 1) * 2.0))


def test_cfg_denoised_gets_only_the_cond_rows_when_the_uncond_pass_is_skipped(callbacks, model):
    shapes = []
    callbacks("cfg_denoised", lambda params: shapes.append(tuple(params.x.shape)))
    results = _sample(_Denoiser(2), 2, cond_scale=1.0)  # CFG 1: the uncond rows are not run
    assert model == [False] * STEPS
    assert shapes == [(2, 4, 2, 2)] * STEPS
    assert all(torch.allclose(result, torch.full_like(result, 3.0)) for result in results)


def test_no_cfg_denoised_callback_no_extra_work(webui):
    from backend.sampling.sampling_function import _cfg_denoised_hook
    from modules import script_callbacks

    assert not script_callbacks.callback_map["callbacks_cfg_denoised"]
    assert _cfg_denoised_hook(object()) is None


def test_list_optimizers_callbacks_run_at_startup(callbacks):
    """A1111 listed the optimizations at startup (``initialize_rest``), the
    available ones, highest priority first."""

    import ast
    from pathlib import Path

    from modules import initialize, sd_unet

    class Optimization:
        def __init__(self, name, priority, available=True):
            self.name, self.priority, self.available = name, priority, available

        def is_available(self):
            return self.available

    asked = []

    def add(found):
        asked.append(True)
        found.extend([Optimization("low", 1), Optimization("missing", 99, available=False), Optimization("high", 10)])

    callbacks("list_optimizers", add)
    assert [optimization.name for optimization in sd_unet.list_optimizers()] == ["high", "low"]
    assert [optimization.name for optimization in sd_unet.optimizers] == ["high", "low"] and asked == [True]

    rest = next(node for node in ast.walk(ast.parse(Path(initialize.__file__).read_text(encoding="utf-8"))) if isinstance(node, ast.FunctionDef) and node.name == "initialize_rest")
    assert "sd_unet.list_optimizers()" in ast.unparse(rest)
