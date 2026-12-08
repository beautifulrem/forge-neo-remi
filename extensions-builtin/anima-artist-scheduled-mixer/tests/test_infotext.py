"""A mixed run's infotext records the panel and pastes back into it: the SPA
paste, ``/infotext/parse`` and the API's infotext replay all read it through
the panel's ``remi.ui`` layout."""

import json

import pytest
from artist_mixer_testlib import _infotext, _p, _panel, _recorded, _row, _run_args, _sampling_pass, harness, layout_of, mixer, runtime


def test_a_generation_records_the_rows_and_controls_in_internal_values():
    params = _recorded(_panel("zh"))
    assert params == _recorded(_panel("en"))  # whatever labels the options came in
    options = json.loads(params[mixer.INFOTEXT_OPTIONS])
    assert options == {
        "strength": 0.85,
        "optimization": mixer.OPT_QUALITY,
        "combine": mixer.COMBINE_CONCAT,
        "fusion": mixer.FUSION_QUALITY_DELTA,
        "apply_uncond": True,
        "hires_independent": True,
        "disable_hires_mixing": False,
    }
    base = json.loads(params[mixer.INFOTEXT_BASE])
    # The enabled rows only; the stage row's timings are those of the base Shift
    style = list(mixer._auto_stage_values(mixer.PRESET_STYLE, 5.0))
    assert base == [
        ['artist "quoted", 米山舞', 0.35, "0,3,5-12", 0.1, 0.8, 0.3, mixer.CURVE_TRIANGLE, mixer.PRESET_CUSTOM, False],
        ["(wlop:1.2)", -0.5, "10-18", *[round(value, 4) for value in style], mixer.CURVE_SMOOTH, mixer.PRESET_STYLE, True],
    ]
    assert [row[0] for row in json.loads(params[mixer.INFOTEXT_HIRES])] == ["hires one", "hires two"]


@pytest.mark.parametrize(
    "p, values",
    [
        (_p(enable_hr=False), _panel()),  # no Hires pass (img2img, or Hires. fix off)
        (_p(), _panel(hires_independent=False)),  # the Hires pass inherits the base rows
        (_p(), _panel(disable_hires_mixing=True)),  # the Hires pass does not mix
    ],
)
def test_the_hires_rows_are_recorded_only_when_the_hires_pass_mixes_with_them(p, values):
    params = _recorded(values, p)
    assert mixer.INFOTEXT_HIRES not in params and mixer.INFOTEXT_BASE in params


def test_the_sampling_pass_writes_the_record_beside_the_summary(monkeypatch):
    p, _unet, _attention = _sampling_pass(monkeypatch)
    try:
        assert p.extra_generation_params["Anima Artist Mixer"].startswith("2 artists")
        expected = mixer.generation_params(p, mixer._MixerArgs.from_args(_run_args(), p))
        assert {key: p.extra_generation_params[key] for key in expected} == expected
        assert json.loads(expected[mixer.INFOTEXT_BASE])[0][0] == "(base artist:-1)"
    finally:
        runtime._cleanup_runtime()


@pytest.mark.parametrize("record_language", ["en", "zh"])
@pytest.mark.parametrize("start", ["defaults", "edited"])
def test_pasting_the_infotext_restores_the_panel(record_language, start):
    """Into a fresh panel (the API's infotext replay) or one with other values (the SPA paste)."""

    params = _recorded(_panel(record_language))
    mixer._paste_plan.cache_clear()
    layout = layout_of()
    begin = None if start == "defaults" else {"enable_cache": False, "global_strength": 0.1, "hires_rows": mixer._table([_row("old")] * 5)}
    pasted = harness.replayed_args(layout, _infotext(params), begin)
    args = mixer._MixerArgs.from_args(pasted, _p())

    # The pasted panel generates with the same rows and controls
    assert mixer.generation_params(_p(), args) == params
    assert args.enable is True and len(args.base_rows) == 2 and len(args.hires_rows) == 2
    # The options are pasted as their internal values
    assert (args.optimization, args.combine_mode, args.fusion_mode) == (mixer.OPT_QUALITY, mixer.COMBINE_CONCAT, mixer.FUSION_QUALITY_DELTA)
    values = dict(zip(mixer.PARAM_NAMES, pasted, strict=True))
    assert values["base_rows"][0]["curve"] == mixer.CURVE_TRIANGLE and values["base_rows"][0]["enabled"] is True
    # The text-encoding cache is a preference, not part of the image
    assert values["enable_cache"] is (start == "defaults")


def test_an_infotext_without_hires_rows_leaves_the_hires_rows_alone():
    params = _recorded(_panel(hires_independent=False))
    pasted = harness.pasted(layout_of(), _infotext(params))
    assert "hires_rows" not in pasted
    assert pasted["hires_independent"] is False and len(pasted["base_rows"]) == 2


@pytest.mark.parametrize(
    "params",
    [
        # What earlier versions wrote: the summary alone
        {"Anima Artist Mixer": "2 artists, strength=0.70, output_avg/interpolate, preset=Balance, shift=3.00"},
        {"Anima Artist Mixer": "disabled: AND prompts are not supported"},
        {},  # a generation without the Mixer
        {mixer.INFOTEXT_OPTIONS: "{not json", mixer.INFOTEXT_BASE: '"a string"', mixer.INFOTEXT_HIRES: "[1, 2"},
    ],
)
def test_an_infotext_without_the_record_leaves_the_panel_alone(params):
    mixer._paste_plan.cache_clear()
    assert harness.pasted(layout_of(), {"Steps": "20", **params}) == {}


def test_the_record_is_keyed_by_the_params_that_restore_it():
    # The infotext keys name the params that carry the panel ("Send to" and
    # reuse read them); every other recorded control is pasted with them
    layout = layout_of()
    assert layout.infotext == {mixer.INFOTEXT_OPTIONS: "enable", mixer.INFOTEXT_BASE: "base_rows", mixer.INFOTEXT_HIRES: "hires_rows"}
    pasted = {name for name, node in layout.by_name.items() if node.paste is not None}
    assert pasted == set(mixer.COMPACT_HEADER_ARGS) - {"enable_cache"} | set(mixer.TABLE_ARGS)
