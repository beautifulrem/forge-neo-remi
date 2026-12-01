import os
import numpy as np
from tqdm import tqdm

import modules.scripts as scripts
from modules.script_callbacks import on_cfg_denoiser, remove_callbacks_for_function, on_infotext_pasted, on_ui_settings
from modules import shared
from remi import ui

COND, UNCOND = 0, 1
"""The branch labels of ``transformer_options["cond_or_uncond"]`` (backend/sampling/sampling_function.py)."""


def flow_told_sigma(sigma, factor):
    """``(told sigma, input scale)`` that tell a rectified-flow model ``factor`` times its noise.

    Detail Daemon tells the model a lower sigma than the latent has, so it reads part of the noise
    as detail. On an eps / v model (SD) the model's input is scaled for the told sigma, so only the
    noise is understated. A rectified-flow (``const``) latent is ``(1 - sigma) * x0 + sigma * noise``
    and its input is not scaled: a lower told sigma also tells the model the image is brighter than
    the latent shows (Anima takes the image as faded and washes it out; models that read the noise
    from the latent leave it in; ``told_fade_share``). Here the
    factor scales the noise-to-signal ratio ``sigma / (1 - sigma)`` (SD's sigma) and the input is
    scaled to the told sigma's signal level, so the model sees what an SD model does: the image as
    it is, with ``factor`` times its noise. ``factor`` below zero is zero (told: no noise left)."""

    factor = max(float(factor), 0.0) if not hasattr(factor, "clamp") else factor.clamp(min=0.0)
    scale = 1.0 / (1.0 - sigma + factor * sigma)
    return factor * sigma * scale, scale


def is_flow_model(sd_model) -> bool:
    """Whether ``sd_model`` is a rectified-flow (``const``) model, whose input is not scaled for
    the sigma it is told (``flow_told_sigma``)."""

    predictor = getattr(getattr(getattr(getattr(sd_model, "forge_objects", None), "unet", None), "model", None), "predictor", None)
    return getattr(predictor, "prediction_type", None) == "const"


# Whether a flow family gets its input scaled with the told sigma (``flow_told_sigma``), by the
# engine of the pass's model: measured with Detail Daemon at +-0.1 forced to each mode on txt2img,
# img2img at denoising strength 0.3-0.9 and a 1.5x Hires pass (Laplacian of off). Anima (2B, 3.8B
# v1.1): scaled +0.1 / -0.1 1.03-1.07 / 0.85-0.95 txt2img, 1.01-1.06 / 0.92-0.98 Hires, 0.98-1.00
# / 1.00 img2img; the told sigma alone 0.85-0.99 at +0.1 (washed out). Qwen-Image (fp8): 0.99-1.01
# either way; scaled holds its tone at larger amounts. Z-Image Turbo: told 1.00-1.07 / 0.94-1.00,
# scaled 1.00-1.01. FLUX.1 dev (fp8): told 1.00-1.04 / 0.99-1.00, scaled 0.99-1.01; FLUX.1 schnell
# (4 steps) 0.98-1.00 either way. Lumina 2: told 1.00-1.09 / 0.88-1.00, scaled 1.00-1.02.
FLOW_FAMILY_SCALED = {"Anima": True, "QwenImage": True, "ZImage": False, "Flux": False, "Lumina2": False}


def flow_family_scaled(sd_model):
    """Whether ``sd_model``'s flow family gets its input scaled (``FLOW_FAMILY_SCALED``, by the
    engine's class), or None for a family not measured, which the first call of each pass
    measures (``told_fade_share``)."""

    return FLOW_FAMILY_SCALED.get(type(sd_model).__name__)


# A flow model of an unlisted family gets its input scaled when its fade share is above this.
# Calibrated, not derived, and not reliable: on the first call of a txt2img pass, probed from the
# sampler's noise (two seeds each), Anima 2B 0.88 / 0.89, Anima-3.8B 0.84 / 0.88, Qwen-Image 0.81 /
# 0.84, Z-Image 0.64 / 0.64, Flux 0.60 / 0.61, Lumina 2 0.50 / 0.53. From the probe's own noise
# (seed 0; seeds 1-3 in brackets), the same on txt2img and img2img at denoising strength 0.3-0.9,
# then a 1.5x Hires pass: Anima 2B 0.85 / 0.93, Anima-3.8B 0.83, Qwen-Image 0.81 / 0.86, Z-Image
# 0.65 (0.65-0.67) / 0.66 on a photo prompt but 0.73 (0.72-0.76) / 0.74 on a portrait one (scaled,
# where the daemon did nothing: 1.00), FLUX.1 dev 0.62 (0.64-0.66) / 0.79 (0.60-0.72; scaled on
# that Hires pass), schnell 0.42 (0.30-0.38) / 0.54 (0.39-0.68), Lumina 2 0.56 (0.52-0.57) / 0.50
# (0.41-0.68). The told families reach 0.79 and the scaled ones start at 0.81, so no limit
# separates them with margin; the measured families are listed instead.
FADE_SHARE_LIMIT = 0.72
# The fade share is measured at this sigma, told this factor of it, from noise of this seed.
FADE_PROBE_SIGMA, FADE_PROBE_FACTOR, FADE_PROBE_SEED = 0.6, 0.9, 0


def told_fade_share(run, args) -> float:
    """How far a flow model reads its noise level from the told sigma rather than from its input:
    the share of an ideal sigma-reader's fade, ``(1 - sigma) / (1 - f * sigma)``, that its
    denoised image takes when told ``f`` times its sigma with the input unchanged (1: from the
    sigma alone, 0: from the input alone). ``run(args)`` is one model call (the denoised image)
    with the call's conditioning. The probe is the model's own image from pure noise (told sigma 1,
    as on the first call of a txt2img pass) remixed with that noise at ``FADE_PROBE_SIGMA``, so it
    takes three extra model calls, made once per pass on a model of a family not listed in
    ``FLOW_FAMILY_SCALED``, and does not depend on the pass's latent.
    Probed from the call's own image, a pass that starts from an image read lower and the
    decision followed its denoising strength: Anima 2B 0.70 / 0.71 / 0.76 / 0.91 on img2img at
    0.3 / 0.45 / 0.6 / 0.9 (as is below 0.6, where +0.1 lost detail, Laplacian 0.98-0.99 of off,
    and scaled held it, 1.00), Qwen-Image 0.56 / 0.57 / 0.69 at 0.3 / 0.45 / 0.6 and 0.97 at
    0.75, Anima-3.8B 0.72 at 0.3, Z-Image 0.46. The noise is drawn from its own generator
    (``FADE_PROBE_SEED``), leaving the sampler's random state alone.

    Why it decides whether the input is scaled (``flow_told_sigma``): told a lower sigma alone,
    a model that reads the sigma (Anima 2B 0.83 / 0.87, 3.8B 0.81, measured on its own sampling
    path at f 0.9, sigma 0.3-0.8) takes the image as faded and washes it out: Detail Daemon at
    +0.1 lost detail (Laplacian 0.88 of off) and -0.1 burnt it in (1.10); with the input scaled
    to the told sigma, +0.1 adds detail (1.03) and -0.1 smooths (0.95), as on SD. On Anima-3.8B
    the told sigma alone recomposed the scene at +0.1 (a washed-out window) and burnt a red streak
    in at -0.1; scaled, 1.07 / 0.85. A model that reads its noise from the input (Lumina 2 0.45 /
    0.47, Flux about 0.35, Z-Image 0.23) leaves the noise it is not told about in the image as
    detail: Lumina at +0.1 1.09 (grass and rock texture) and -0.1 0.88, Z-Image 1.03 / 0.97;
    scaled, the input looks as noisy to it as before and the daemon did nothing (Lumina 1.00 /
    1.00, Z-Image 1.00 / 1.00), on Flux it turned slightly the wrong way (0.98 / 1.01). Qwen-Image
    (0.56 on its path) keeps its detail either way (1.00); told alone its tone drifts at larger
    amounts (mean 108 to 121 at f 1.25), scaled it holds (107). Pushed far (f 0.8-0.9 over sigma
    0.75-0.95) the told sigma alone breaks the input readers too, the
    leftover noise turning to speckle and debris; the daemon's own amounts stay below that. The
    other measured differences do not decide it: every flow wrapper here hands the model its
    latent unscaled, and the timestep each model reads (sigma on Anima, ``1 - sigma`` on Lumina 2,
    ``1000 * (1 - sigma)`` on Z-Image, ``1000 * sigma`` on Flux and Qwen-Image) does not order the
    models as the share does (Lumina 2 and Anima both read a 0-1 value)."""

    import torch

    x, sigma = args["input"], args["timestep"]
    generator = torch.Generator().manual_seed(FADE_PROBE_SEED)
    noise = torch.randn(x.shape, generator=generator).to(device=x.device)
    denoised = run({**args, "input": noise.to(x), "timestep": torch.ones_like(sigma)}).float()
    probe_sigma = torch.full_like(sigma, FADE_PROBE_SIGMA)
    probe = ((1 - FADE_PROBE_SIGMA) * denoised + FADE_PROBE_SIGMA * noise).to(x)
    true = run({**args, "input": probe, "timestep": probe_sigma}).float().flatten(1)
    told = run({**args, "input": probe, "timestep": probe_sigma * FADE_PROBE_FACTOR}).float().flatten(1)
    true, told = true - true.mean(1, keepdim=True), told - told.mean(1, keepdim=True)
    kept = float(((told * true).sum(1) / (true * true).sum(1).clamp(min=1e-12)).mean())
    ideal = (1 - FADE_PROBE_SIGMA) / (1 - FADE_PROBE_FACTOR * FADE_PROBE_SIGMA)
    return (1 - kept) / (1 - ideal)


def _rows(values, like):
    """``values`` (one per row) shaped to multiply ``like`` row-wise."""
    return values.reshape(values.shape[0], *([1] * (like.ndim - 1))).to(like)


def branch_factors(timestep, cond_or_uncond, scales):
    """The factor of each row of a model call (``timestep``: one sigma per row) from its branch's
    factor in ``scales``, or None when every one is 1. The call's rows are ``cond_or_uncond``'s
    chunks in order, each as many rows as the others: Forge batches cond and uncond in one call,
    or runs them as separate calls (MPS, CPU, or when they do not fit), and with CFG 1 there is no
    uncond chunk at all."""

    chunks = len(cond_or_uncond)
    if chunks == 0 or timestep.shape[0] % chunks:
        return None
    factors = [float(scales.get(branch, 1.0)) for branch in cond_or_uncond]
    if all(factor == 1.0 for factor in factors):
        return None
    import torch

    factors = torch.tensor(factors, dtype=timestep.dtype, device=timestep.device)
    return factors.repeat_interleave(timestep.shape[0] // chunks)


def branch_timesteps(timestep, cond_or_uncond, scales):
    """``timestep`` (one sigma per row of a model call) with each branch's rows scaled by its factor
    in ``scales`` (see ``branch_factors``)."""

    factors = branch_factors(timestep, cond_or_uncond, scales)
    return timestep if factors is None else timestep * factors


def probe_call_args(args):
    """``args`` of a model call marked as a measurement (``PROBE_CALL_KEY`` in its
    ``transformer_options``): features that collect from the model's forwards skip it."""

    from modules.anima_support import PROBE_CALL_KEY

    c = dict(args.get("c") or {})
    c["transformer_options"] = {**(c.get("transformer_options") or {}), PROBE_CALL_KEY: "detail_daemon"}
    return {**args, "c": c}


def branch_sigma_wrapper(previous, scales, flow=lambda: False, measure=None):
    """A ``model_function_wrapper`` that runs each model call with its cond / uncond rows' sigmas
    scaled by ``scales()`` (``{COND: factor, UNCOND: factor}``, read per call), then delegates to
    the wrapper it replaces (``previous``), or to the model. ``flow()``: the model's rows
    also get their input scaled (``flow_told_sigma``; ``told_fade_share``). ``measure(run, args)``
    sees every call first, with ``run`` a call of the model itself: its probe calls bypass the
    wrappers in ``previous``, which keep per-call state (Anima Guidance records the sigmas of its
    zero-init steps, Spectrum counts a new sigma as a step), and are marked (``probe_call_args``)
    for the module patches of the wrappers around this one (FreeFuse collects its masks from the
    forwards of its collect step and skips them)."""

    from modules.anima_support import call_model_wrapper, inherit_wrapper_flags

    def wrapper(model_function, args):
        if measure is not None:
            measure(lambda a: call_model_wrapper(None, model_function, probe_call_args(a)), args)
        current = scales()
        if any(factor != 1.0 for factor in current.values()):
            timestep = args["timestep"]
            factors = branch_factors(timestep, args.get("cond_or_uncond") or (), current)
            if factors is not None and flow():
                told, scale = flow_told_sigma(timestep, factors)
                args = {**args, "timestep": told, "input": args["input"] * _rows(scale, args["input"])}
            elif factors is not None:
                args = {**args, "timestep": timestep * factors}
        return call_model_wrapper(previous, model_function, args)

    # Spectrum may not forecast around it: a forecast step would skip the adjustment
    return inherit_wrapper_flags(wrapper, previous, spectrum_cache_safe=False)


def add_settings():
    section = ('detail_daemon', "Detail Daemon")
    shared.opts.add_option("detail_daemon_count", shared.OptionInfo(
        6, "Daemon count", ui.Slider, {"minimum": 1, "maximum": 10, "step": 1}, section=section).needs_reload_ui())
    shared.opts.add_option("detail_daemon_verbose", shared.OptionInfo(
        False, "Verbose", ui.Toggle, section=section))

on_ui_settings(add_settings)

def parse_infotext(infotext, params):
    try:
        raw = params['Detail Daemon']
        if raw.startswith("D"):
            daemons = raw.split(";")
            if len(daemons) > shared.opts.data.get("detail_daemon_count", 6):
                tqdm.write(f"\033[31mDetail Daemon:\033[0m Need more daemons! Go to 'Settings > Uncategorized > Detail Daemon' and increase count to {len(daemons)}.")
            dd_dict = {}
            for idx, daemon in enumerate(daemons):
                tag, values = daemon.split(":")
                vals = values.split(",")
                dd_dict[f"active{idx + 1 if idx > 0 else ''}"] = bool(int(vals[0]))
                dd_dict[f"hr{idx + 1 if idx > 0 else ''}"] = bool(int(vals[1]))
                dd_dict[f"mode{idx + 1 if idx > 0 else ''}"] = vals[2]
                dd_dict[f"amount{idx + 1 if idx > 0 else ''}"] = float(vals[3])
                dd_dict[f"st{idx + 1 if idx > 0 else ''}"] = float(vals[4])
                dd_dict[f"ed{idx + 1 if idx > 0 else ''}"] = float(vals[5])
                dd_dict[f"bias{idx + 1 if idx > 0 else ''}"] = float(vals[6])
                dd_dict[f"exp{idx + 1 if idx > 0 else ''}"] = float(vals[7])
                dd_dict[f"st_offset{idx + 1 if idx > 0 else ''}"] = float(vals[8])
                dd_dict[f"ed_offset{idx + 1 if idx > 0 else ''}"] = float(vals[9])
                dd_dict[f"fade{idx + 1 if idx > 0 else ''}"] = float(vals[10])
                dd_dict[f"smooth{idx + 1 if idx > 0 else ''}"] = bool(int(vals[11]))
            params['Detail Daemon'] = dd_dict
        else:
            # fallback to old format for backward compatibility
            d = {}
            for s in raw.split(','):
                k, _, v = s.partition(':')
                d[k.strip()] = v.strip()
            params['Detail Daemon'] = d
    except Exception:
        pass

on_infotext_pasted(parse_infotext)


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]

DAEMON_PARAMS = ("active", "hires", "mode", "start", "end", "bias", "amount", "exponent", "start_offset", "end_offset", "fade", "smooth")
"""One daemon's arguments, in process() order (param names are ``d<n>_<name>``)."""

INFOTEXT_KEYS = {
    "active": "active", "hires": "hr", "mode": "mode", "start": "st", "end": "ed", "bias": "bias", "amount": "amount",
    "exponent": "exp", "start_offset": "st_offset", "end_offset": "ed_offset", "fade": "fade", "smooth": "smooth",
}
"""Param → key of the parsed ``Detail Daemon`` infotext (daemon 2 and up append their number)."""

LEGACY_KEYS = {
    "mode": "DD_mode", "amount": "DD_amount", "start": "DD_start", "end": "DD_end", "bias": "DD_bias", "exponent": "DD_exponent",
    "start_offset": "DD_start_offset", "end_offset": "DD_end_offset", "fade": "DD_fade", "smooth": "DD_smooth",
}
"""The first daemon also reads the infotext of the single-daemon versions (``DD_*`` keys)."""


def daemon_count() -> int:
    return min(max(int(shared.opts.data.get("detail_daemon_count", 6)), 1), len(ROMAN))


def extract_infotext(d: dict, key, old_key=None):
    parsed = d.get('Detail Daemon')
    if parsed is not None:
        return parsed.get(key) if isinstance(parsed, dict) else None
    return d.get(old_key)


def _paste(index: int, name: str):
    """The paste function of daemon ``index``'s param ``name``, as the Gradio UI read it."""

    if index == 0:
        key, old_key = INFOTEXT_KEYS[name], LEGACY_KEYS.get(name)
        if name == "active":
            return lambda d: extract_infotext(d, key) or 'Detail Daemon' in d or 'DD_enabled' in d
        if name == "hires":
            return lambda d: extract_infotext(d, key) or False
        return lambda d: extract_infotext(d, key, old_key)
    key = f"{INFOTEXT_KEYS[name]}{index + 1}"
    if name == "active":
        return lambda d: extract_infotext(d, key) or False
    return lambda d: extract_infotext(d, key)


def daemon_params(index: int):
    """The controls of daemon ``index`` (a tab)."""

    def name(param):
        return f"d{index + 1}_{param}"

    def common(param):
        return {"paste": _paste(index, param)}

    return [
        ui.Row(
            ui.Toggle(name("active"), False, label="Active", **common("active")),
            ui.Toggle(name("hires"), False, label="Hires Pass", **common("hires")),
            ui.Toggle(name("smooth"), True, label="Smooth", **common("smooth")),
            ui.Choice(name("mode"), ["both", "cond", "uncond"], "both", label="Mode", **common("mode")),
        ),
        # Numbers, not sliders: the amount and offsets may go past -1..1
        ui.Row(
            ui.Number(name("amount"), 0.10, step=.01, precision=4, label="Amount", **common("amount")),
            ui.Number(name("start_offset"), 0.0, step=.01, precision=4, label="Start Offset", **common("start_offset")),
            ui.Number(name("end_offset"), 0.0, step=.01, precision=4, label="End Offset", **common("end_offset")),
        ),
        ui.Row(
            ui.Slider(name("start"), 0.0, 1.0, 0.2, .01, label="Start", **common("start")),
            ui.Slider(name("end"), 0.0, 1.0, 0.8, .01, label="End", **common("end")),
        ),
        ui.Row(
            ui.Slider(name("bias"), 0.0, 1.0, 0.5, .01, label="Bias", **common("bias")),
            ui.Slider(name("exponent"), 0.0, 10.0, 1.0, .05, label="Exponent", **common("exponent")),
        ),
        ui.Slider(name("fade"), 0.0, 1.0, 0.0, .05, label="Fade", **common("fade")),
    ]


class Script(scripts.Script):

    def __init__(self):
        self.tab_param_count = len(DAEMON_PARAMS)
        self.param_order = None

    def title(self):
        return "Detail Daemon"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def params(self, is_img2img):
        count = daemon_count()
        self.tab_param_count = len(DAEMON_PARAMS)
        # process() reads the enable toggle, then each daemon's params; the
        # curve preview and the selected tab come last (never read).
        self.param_order = ("enabled", *(f"d{i + 1}_{param}" for i in range(count) for param in DAEMON_PARAMS), "daemon", "curves")
        return ui.Section(
            "Detail Daemon",
            enable=ui.Toggle("enabled", False, label="Detail Daemon", paste=lambda d: 'Detail Daemon' in d or 'DD_enabled' in d),
            children=[
                ui.Custom(
                    "curves",
                    "sigma-curve",
                    None,
                    props={"daemons": [{"prefix": f"d{i + 1}_", "title": ROMAN[i], "value": str(i + 1)} for i in range(count)], "tab": "daemon", "enable": "enabled"},
                    label="",
                ),
                ui.Choice("daemon", [(ROMAN[i], str(i + 1)) for i in range(count)], "1", label="Daemon", hidden=True),
                ui.Tabs(*(ui.Tab(ROMAN[i], daemon_params(i), value=str(i + 1)) for i in range(count)), bind="daemon"),
            ],
        )

    def process(self, p, enabled, *all_daemon_args):
        self.daemon_data = []
        self.branch_scale = {COND: 1.0, UNCOND: 1.0}
        if not enabled:
            self._remove_callback()
            return

        if p.sampler_name in ["DPM adaptive", "HeunPP2"]:
            tqdm.write(f'\033[31mDetail Daemon:\033[0m Selected sampler ({p.sampler_name}) is not supported.')
            self._remove_callback()
            return

        extra_gen_texts = []
        num_daemons = len(all_daemon_args) // self.tab_param_count

        for i in range(num_daemons):
            start_idx = i * self.tab_param_count
            end_idx = start_idx + self.tab_param_count
            daemon_args = all_daemon_args[start_idx:end_idx]

            active, hires, mode, start, end, bias, amount, exponent, start_offset, end_offset, fade, smooth = daemon_args

            # TODO? XYZ support for other channels
            if (i == 0) :
                mode = getattr(p, "DD_mode", mode)
                amount = getattr(p, "DD_amount", amount)
                start = getattr(p, "DD_start", start)
                end = getattr(p, "DD_end", end)
                bias = getattr(p, "DD_bias", bias)
                exponent = getattr(p, "DD_exponent", exponent)
                start_offset = getattr(p, "DD_start_offset", start_offset)
                end_offset = getattr(p, "DD_end_offset", end_offset)
                fade = getattr(p, "DD_fade", fade)
                smooth = getattr(p, "DD_smooth", smooth)

            if active:
                daemon_schedule_params = {
                    "start": start,
                    "end": end,
                    "bias": bias,
                    "amount": amount,
                    "exponent": exponent,
                    "start_offset": start_offset,
                    "end_offset": end_offset,
                    "fade": fade,
                    "smooth": smooth
                }

                self.daemon_data.append({
                    'name': f'Daemon {i+1}',
                    'mode': mode,
                    'schedule': None,
                    'schedule_params': daemon_schedule_params,
                    'hires': hires,
                    'multiplier': .1  # Add slider for this?
                })

                text = ",".join([
                    str(int(active)), str(int(hires)), mode, f"{amount}", f"{start}", f"{end}", f"{bias}",
                    f"{exponent}", f"{start_offset}", f"{end_offset}", f"{fade:}", str(int(smooth))
                ])
                extra_gen_texts.append(f"D{i+1}:{text}")

        if extra_gen_texts:
            p.extra_generation_params['Detail Daemon'] = ";".join(extra_gen_texts)

        if not hasattr(self, 'callback_added'):
            on_cfg_denoiser(self.denoiser_callback)
            self.callback_added = True
        self.flow = self.flow_model = self.flow_pending = False
        self.cfg_scale = p.cfg_scale
        # The host samples the Hires. fix pass with its own CFG (sd_samplers_cfg_denoiser)
        self.hr_cfg = getattr(p, "hr_cfg", p.cfg_scale)
        self.batch_size = p.batch_size
        self.is_hires_pass = False

    def before_process_batch(self, p, *args, **kwargs):
        self.is_hires_pass = False

    def before_hr(self, p, *args):
        self.is_hires_pass = True

    def process_before_every_sampling(self, p, *args, **kwargs):
        # The pass's model (a Hires. fix checkpoint may differ): a flow model gets its input scaled
        # as its family is listed (flow_family_scaled); a flow model of an unlisted family measures
        # it on the first call of the pass (told_fade_share), with the told sigma alone until then;
        # other models, the told sigma alone
        self.flow = False
        if not hasattr(self, 'callback_added'):
            return
        active = [daemon for daemon in self.daemon_data if daemon['hires'] == self.is_hires_pass]
        model = getattr(p, "sd_model", None)
        self.flow_model = bool(active) and is_flow_model(model)
        family = flow_family_scaled(model) if self.flow_model else None
        self.flow = bool(family)
        self.flow_pending = self.flow_model and family is None
        # `cond` / `uncond` (and every mode on a flow model) scale the sigma of their branch's rows
        # in each model call
        if not self.flow_model and all(daemon['mode'] == "both" for daemon in active):
            return
        unet = p.sd_model.forge_objects.unet.clone()
        unet.set_model_unet_function_wrapper(branch_sigma_wrapper(unet.model_options.get("model_function_wrapper"), lambda: self.branch_scale, lambda: self.flow, self._measure_flow))
        p.sd_model.forge_objects.unet = unet

    def _measure_flow(self, run, args):
        if not getattr(self, "flow_pending", False):
            return
        self.flow_pending = False
        self.fade_share = told_fade_share(run, args)
        self.flow = self.fade_share > FADE_SHARE_LIMIT
        if shared.opts.data.get("detail_daemon_verbose", False):
            tqdm.write(f'\033[32mDetail Daemon:\033[0m fade share {self.fade_share:.3f}: input {"scaled" if self.flow else "as is"}')

    def _remove_callback(self):
        self.branch_scale = {COND: 1.0, UNCOND: 1.0}
        if hasattr(self, 'callback_added'):
            remove_callbacks_for_function(self.denoiser_callback)
            delattr(self, 'callback_added')

    def postprocess(self, p, processed, *args):
        self._remove_callback()

    def cleanup(self, p, *args):
        # Runs even when generation raises, so the global callback never leaks.
        self._remove_callback()

    def denoiser_callback(self, params):
        # This step's model calls (branch_sigma_wrapper) scale their cond / uncond rows by these
        self.branch_scale = branch_scale = {COND: 1.0, UNCOND: 1.0}
        for daemon in self.daemon_data:
            if daemon['hires'] != self.is_hires_pass:
                continue

            name = daemon['name']
            mode = daemon['mode']
            step = max(params.sampling_step, params.denoiser.step)
            steps = max(params.total_sampling_steps, params.denoiser.total_steps)
            actual_steps = steps - max(steps // params.denoiser.steps - 1, 0)
            idx = min(step, actual_steps - 1)

            if daemon['schedule'] is None:
                daemon['schedule'] = self.make_schedule(actual_steps, **daemon['schedule_params'])

            schedule = daemon['schedule']
            multiplier = schedule[idx] * daemon['multiplier']

            # Forge runs cond and uncond from one sigma per image (params.sigma), so the branch
            # modes scale their rows in the model calls instead (branch_sigma_wrapper)
            if mode == "cond":
                branch_scale[COND] *= 1 - multiplier
            elif mode == "uncond":
                branch_scale[UNCOND] *= 1 + multiplier
            else:
                cfg_scale = self.hr_cfg if self.is_hires_pass else self.cfg_scale
                if getattr(self, "flow_model", False):
                    # a flow model's rows are told in its calls (branch_sigma_wrapper), where its
                    # first call has measured whether its input is scaled (told_fade_share)
                    branch_scale[COND] *= 1 - multiplier * cfg_scale
                    branch_scale[UNCOND] *= 1 - multiplier * cfg_scale
                else:
                    params.sigma *= 1 - multiplier * cfg_scale

            if shared.opts.data.get("detail_daemon_verbose", False):
                tqdm.write(f'\033[32mDetail Daemon:\033[0m {name} | mode: {mode} | sigma: {params.sigma} | cond x{branch_scale[COND]:.4f} | uncond x{branch_scale[UNCOND]:.4f} | step: {idx}/{actual_steps - 1} | multiplier: {multiplier:.4f}')

    def make_schedule(self, steps, start, end, bias, amount, exponent, start_offset, end_offset, fade, smooth):
        start = min(start, end)
        mid = start + bias * (end - start)
        multipliers = np.zeros(steps)

        start_idx, mid_idx, end_idx = [int(round(x * (steps - 1))) for x in [start, mid, end]]

        start_values = np.linspace(0, 1, mid_idx - start_idx + 1)
        if smooth:
            start_values = 0.5 * (1 - np.cos(start_values * np.pi))
        start_values = start_values ** exponent
        if start_values.any():
            start_values *= (amount - start_offset)
            start_values += start_offset

        end_values = np.linspace(1, 0, end_idx - mid_idx + 1)
        if smooth:
            end_values = 0.5 * (1 - np.cos(end_values * np.pi))
        end_values = end_values ** exponent
        if end_values.any():
            end_values *= (amount - end_offset)
            end_values += end_offset

        multipliers[start_idx:mid_idx+1] = start_values
        multipliers[mid_idx:end_idx+1] = end_values
        multipliers[:start_idx] = start_offset
        multipliers[end_idx+1:] = end_offset
        multipliers *= 1 - fade

        return multipliers


def xyz_support():
    for scriptDataTuple in scripts.scripts_data:
        if os.path.basename(scriptDataTuple.path) == 'xyz_grid.py':
            xy_grid = scriptDataTuple.module

            def confirm_mode(p, xs):
                for x in xs:
                    if x not in ['both', 'cond', 'uncond']:
                        raise RuntimeError(f'Invalid Detail Daemon Mode: {x}')
            mode = xy_grid.AxisOption(
                '[Detail Daemon] Mode',
                str,
                xy_grid.apply_field('DD_mode'),
                confirm=confirm_mode
            )
            amount = xy_grid.AxisOption(
                '[Detail Daemon] Amount',
                float,
                xy_grid.apply_field('DD_amount')
            )
            start = xy_grid.AxisOption(
                '[Detail Daemon] Start',
                float,
                xy_grid.apply_field('DD_start')
            )
            end = xy_grid.AxisOption(
                '[Detail Daemon] End',
                float,
                xy_grid.apply_field('DD_end')
            )
            bias = xy_grid.AxisOption(
                '[Detail Daemon] Bias',
                float,
                xy_grid.apply_field('DD_bias')
            )
            exponent = xy_grid.AxisOption(
                '[Detail Daemon] Exponent',
                float,
                xy_grid.apply_field('DD_exponent')
            )
            start_offset = xy_grid.AxisOption(
                '[Detail Daemon] Start Offset',
                float,
                xy_grid.apply_field('DD_start_offset')
            )
            end_offset = xy_grid.AxisOption(
                '[Detail Daemon] End Offset',
                float,
                xy_grid.apply_field('DD_end_offset')
            )
            fade = xy_grid.AxisOption(
                '[Detail Daemon] Fade',
                float,
                xy_grid.apply_field('DD_fade')
            )
            smooth = xy_grid.AxisOption(
                '[Detail Daemon] Smooth',
                bool,
                xy_grid.apply_field('DD_smooth')
            )
            xy_grid.axis_options.extend([
                mode,
                amount,
                start,
                end,
                bias,
                exponent,
                start_offset,
                end_offset,
                fade,
                smooth,
            ])


try:
    xyz_support()
except Exception as e:
    tqdm.write(f'f"\033[31mDetail Daemon:\033[0m Error trying to add XYZ plot options for Detail Daemon: {e}')
