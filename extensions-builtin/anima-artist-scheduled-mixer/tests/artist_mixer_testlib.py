"""Shared fixtures, harness, and test helpers for ``anima-artist-scheduled-mixer`` tests."""

import importlib.util
import types
from pathlib import Path
from types import SimpleNamespace

import torch
from lib_artist_mixer import runtime

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "anima_artist_scheduled_mixer.py"

_spec = importlib.util.spec_from_file_location("remi_anima_lora_harness", ROOT.parents[1] / "tests" / "remi_anima_lora_harness.py")
assert _spec is not None and _spec.loader is not None
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)

mixer = harness.load_script(SCRIPT, "anima_artist_mixer_under_test")


def layout_of(tab="txt2img"):
    return harness.script_layout(mixer.Script(), tab)


class _Attention:
    """Row-independent stand-in for a cross-attention forward that records calls."""

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def __call__(self, x, context=None, rope_emb=None, transformer_options=None):
        opts = transformer_options or {}
        self.calls.append((x.shape[0], context, dict(opts)))
        if self.fail and opts.get("anima_nag_skip"):
            raise RuntimeError("artist forward failed")
        return attend(x, context)


def attend(x, context):
    return torch.tanh(x * context.mean(dim=(1, 2)).view(-1, 1, 1) + context.sum(dim=(1, 2)).view(-1, 1, 1) * 0.01)


def _state(combine=runtime.COMBINE_OUTPUT_AVG, fusion=runtime.FUSION_INTERPOLATE, apply_uncond=False, batched=False, weights=(0.6, 0.3)):
    torch.manual_seed(0)
    artists = [
        runtime.ArtistRuntime(f"artist{index}", weight, {0}, 0.0, 1.0, 0.5, mixer.CURVE_HOLD, torch.randn(1, 3, 4))
        for index, weight in enumerate(weights)
    ]
    # Output average batches its artist forwards until that fails once:
    # batched=False takes the serial path it falls back to.
    return runtime.MixerState("run", True, 0.8, combine, fusion, apply_uncond, artists, batched_disabled=not batched)


def _inputs(batch=2):
    torch.manual_seed(1)
    return torch.randn(batch, 6, 4), torch.randn(batch, 3, 4)


def _dispatch(state, forward, x, context, markers):
    return runtime._dispatch_cross_attn(forward, 0, state, x, context=context, transformer_options={"cond_or_uncond": markers})


class _CrossAttn(torch.nn.Module):
    context_dim = 4

    def forward(self, x, context=None, rope_emb=None, transformer_options=None):
        return attend(x, context)


class _Unet:
    """Anima-shaped patcher stand-in: one block whose cross-attn can be patched."""

    def __init__(self):
        self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=[types.SimpleNamespace(cross_attn=_CrossAttn())]))
        self.model_options = {}

    def clone(self):
        return self


def _run_args(enable_hires_rows=False, disable_hires_mixing=False):
    width = len(mixer.TABLE_HEADERS)

    def row(artist):
        return [True, artist, 1.0, "0-51", 0.0, 1.0, 0.5, mixer.CURVE_HOLD, mixer.PRESET_CUSTOM, False]

    base = row("(base artist:-1)") + [None] * (width * (mixer.MAX_ARTIST_ROWS - 1))
    hires = row("hires artist") + [None] * (width * (mixer.MAX_ARTIST_ROWS - 1))
    head = [True, 1, 1, enable_hires_rows, disable_hires_mixing, 3.0, 3.0, 0.7, mixer.OPT_BALANCE, runtime.COMBINE_OUTPUT_AVG, runtime.FUSION_INTERPOLATE, False, False]
    return head + base + hires


def _run_p(**kwargs):
    # firstpass_steps: the base pass's total steps, as setup_conds sets them
    kwargs.setdefault("firstpass_steps", 20)
    return SimpleNamespace(is_api=True, extra_generation_params={}, sd_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=_Unet())), **kwargs)


def _sampling_pass(monkeypatch, **kwargs):
    """A pass set up by process_before_every_sampling: ``(p, unet, cross_attn)``."""
    monkeypatch.setattr(mixer, "_build_artists", lambda *args: _state().artists)
    p = _run_p(**kwargs)
    mixer.Script().process_before_every_sampling(p, *_run_args())
    unet = p.sd_model.forge_objects.unet
    return p, unet, unet.model.diffusion_model.blocks[0].cross_attn


def _row(artist, weight=1.0, blocks="0-51", start=0.0, end=1.0, peak=0.5, curve=mixer.CURVE_HOLD, stage=mixer.PRESET_CUSTOM, auto=False, enabled=True):
    return [enabled, artist, weight, blocks, start, end, peak, curve, stage, auto]


def _panel(language="en", hires_independent=True, disable_hires_mixing=False):
    """Named values of a panel: three base rows (one disabled, one on an
    auto-shifted stage) and two independent hires rows. ``language``: the
    labels its options are given in (templates and API callers may use the
    Gradio panel's labels in either language)."""

    def label(group, key):
        return mixer._option_label(group, key, language)

    yes, no = mixer._bool_label(True, language), mixer._bool_label(False, language)
    base = [
        _row('artist "quoted", 米山舞', 0.35, "0,3,5-12", 0.1, 0.8, 0.3, label("curve", mixer.CURVE_TRIANGLE), label("stage", mixer.PRESET_CUSTOM), no, yes),
        _row("disabled artist", enabled=no),
        _row("(wlop:1.2)", -0.5, "10-18", curve=label("curve", mixer.CURVE_SMOOTH), stage=label("stage", mixer.PRESET_STYLE), auto=yes, enabled=yes),
    ]
    hires = [_row("hires one", 0.8, curve=label("curve", mixer.CURVE_BACK)), _row("hires two", 1.5, "-1", 0.2, 0.9, 0.6)]
    return {
        "enable": True,
        "hires_independent": hires_independent,
        "disable_hires_mixing": disable_hires_mixing,
        "global_strength": 0.85,
        "optimization": mixer.OPT_QUALITY,
        "combine_mode": mixer.COMBINE_CONCAT,
        "fusion_mode": mixer.FUSION_QUALITY_DELTA,
        "apply_uncond": True,
        "enable_cache": False,
        "base_rows": mixer._table(base),
        "hires_rows": mixer._table(hires),
    }


def _p(enable_hr=True):
    return SimpleNamespace(enable_hr=enable_hr, distilled_cfg_scale=5.0, hr_distilled_cfg=3.0)


def _args(values=None):
    """The script args of a panel (the API may give the options as labels)."""
    values = values or _panel()
    return [values.get(name, default) for name, default in zip(mixer.PARAM_NAMES, layout_of().defaults().values(), strict=True)]


def _recorded(values=None, p=None):
    p = p or _p()
    return mixer.generation_params(p, mixer._MixerArgs.from_args(_args(values), p))


def _infotext(params):
    return {"Steps": "20", "Distilled CFG Scale": "5.0", "Hires Distilled CFG Scale": "3.0", **params, "Seed": "1"}
