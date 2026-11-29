"""The forecasting mode is a script argument like the other settings: an API
call or a queued job runs the mode it was given (Chebyshev when it gives
none), not the one the last UI user picked, and a run's infotext pastes it
back."""

import pathlib
import sys
from types import SimpleNamespace

import pytest
import remi_port_harness as harness
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib_spectrum.modes import FORECAST_MODES  # noqa: E402
from lib_spectrum.presets import DEFAULTS, ENABLE_KEY, INFOTEXT_KEYS, PresetManager  # noqa: E402

SCRIPT = ROOT / "scripts" / "spectrum.py"
KEY = "spec_forecast_mode"


def _load():
    PresetManager.presets = {}  # the import must not create presets.json
    return harness.load_script(SCRIPT, "spectrum_forecast_mode_under_test")


spectrum = _load()


@pytest.fixture(scope="module")
def webui():
    from remi.testing import webui_state

    with webui_state() as state:
        yield state


@pytest.fixture(autouse=True)
def _environment(webui, monkeypatch, tmp_path):
    monkeypatch.setattr(spectrum.paths, "data_path", str(tmp_path))
    yield
    spectrum.set_active_forecast_mode(None)


@pytest.fixture
def layout(webui):
    return harness.script_layout(spectrum.SpectrumForForge())


class _FakePatcher:
    def __init__(self):
        self.model = SimpleNamespace(diffusion_model=torch.nn.Identity(), predictor=object())
        self.model_options = {}

    def clone(self):
        return self

    def set_model_unet_function_wrapper(self, wrapper):
        self.model_options["model_function_wrapper"] = wrapper


def _run(*args):
    p = SimpleNamespace(
        sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=_FakePatcher())),
        extra_generation_params={},
        is_hr_pass=False,
        steps=20,
        sampler_name="Euler",
        scheduler="Simple",
        cfg_scale=4.0,
        distilled_cfg_scale=3.0,
    )
    script = spectrum.SpectrumForForge()
    script.process_before_every_sampling(p, True, *args, x=torch.zeros(2, 16, 8, 8))
    mode = p._spectrum_states[0].forecast_mode
    script.cleanup(p)
    return mode, p.extra_generation_params


def _replay(layout, params: dict, start: dict | None = None) -> list:
    from modules.infotext_utils import parse_generation_parameters, quote

    line = "Steps: 20, Sampler: Euler, " + ", ".join(f"{key}: {quote(value)}" for key, value in params.items())
    values, problems = layout.paste(parse_generation_parameters(f"a prompt\n{line}", []))
    assert problems == []
    return layout.values_to_args({**(start or {}), **values})


def _select_in_the_ui(mode):
    from remi import ui

    ui.call_action(spectrum.SpectrumForForge(), "set_forecast_mode", ui.ActionContext(tab="txt2img", owner="spectrum_integrated"), {"forecast_mode": mode})


def test_the_mode_is_the_last_script_argument(layout):
    assert layout.names == ["enable", *spectrum.PARAM_NAMES, "preset_name", "forecast_mode"]
    assert layout.by_name["forecast_mode"].arg
    assert layout.values_to_args({}) == [False, *DEFAULTS, "", FORECAST_MODES[0]]


@pytest.mark.parametrize("mode", FORECAST_MODES)
def test_a_run_uses_the_mode_it_was_given_not_the_ui_selection(mode):
    _select_in_the_ui("MagCache" if mode != "MagCache" else "TaylorSeer")
    used, params = _run(*DEFAULTS, "", mode)
    assert used == mode
    assert params.get(KEY) == (None if mode == FORECAST_MODES[0] else mode)  # the default stays out of the infotext


def test_an_older_argument_list_without_the_mode_runs_chebyshev():
    # 16 values: an API payload or a queued job from before the mode was an argument
    _select_in_the_ui("TaylorSeer")
    used, params = _run(*DEFAULTS, "")
    assert used == "Chebyshev" and KEY not in params


def test_the_ui_default_is_chebyshev_whatever_another_user_picked(layout):
    _select_in_the_ui("MagCache")
    assert harness.script_layout(spectrum.SpectrumForForge()).defaults()["forecast_mode"] == "Chebyshev"


@pytest.mark.parametrize("mode", FORECAST_MODES[1:])
def test_a_recorded_mode_pastes_back(layout, mode):
    _used, params = _run(*DEFAULTS, "", mode)
    args = _replay(layout, params)
    assert args[-1] == mode
    assert _run(*args[1:])[1] == params


def test_a_chebyshev_run_pastes_back_chebyshev(layout):
    # It records no mode key: pasting it over another mode must not keep that one
    _used, params = _run(*DEFAULTS, "", "Chebyshev")
    assert ENABLE_KEY in params and KEY not in params
    assert _replay(layout, params, start={"forecast_mode": "TaylorSeer"})[-1] == "Chebyshev"


def test_infotext_without_spectrum_leaves_the_mode_alone(layout):
    assert _replay(layout, {"CFG scale": 7}, start={"forecast_mode": "MagCache"})[-1] == "MagCache"


def test_the_mode_reads_back_from_its_infotext_key(layout):
    assert layout.infotext[KEY] == "forecast_mode"
    assert set(INFOTEXT_KEYS) < set(layout.infotext)
