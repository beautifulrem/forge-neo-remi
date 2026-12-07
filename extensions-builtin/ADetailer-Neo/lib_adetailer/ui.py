"""ADetailer's parameters as a ``remi.ui`` layout.

The panel holds the main toggle, "Skip img2img" and one tab per model
(setting ``ad_max_models``) with that model's detector, prompts, detection,
mask, inpaint and ControlNet params. Each tab's params are named after the
``ALL_ARGS`` attributes with the tab's suffix (``ad_model``, ``ad_model_2nd``,
...) and written to / read from the same infotext keys as before.

Positionally (``param_order``) the script receives ``ad_enable``,
``ad_skip_img2img``, every tab's params in ``ALL_ARGS`` order, then one hidden
UI-only flag per tab (:data:`WORLD_FLAG`); :func:`pack_args` turns them back
into the one dict per model that ``AfterDetailerScript`` has always processed
(and that A1111 API clients still send through ``alwayson_scripts``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from modules.launch_utils import is_installed
from remi import ui

from . import __version__
from .args import ALL_ARGS, MASK_MERGE_INVERT
from .controlnet import CNET_AVAILABLE, get_cn_models, get_cn_modules

MAX_MODELS = 8
"""Upper bound of the ``ad_max_models`` setting."""

REFRESH_ACTION = "refresh_models"
MODEL_CHANGED_ACTION = "ad_model_changed"
WORLD_FLAG = "ad_model_is_world"
"""Per-tab hidden flag: the tab's detector is a YOLO-World model (shows
"Detector Classes"); set by :data:`MODEL_CHANGED_ACTION`, never processed."""
SAME_SAMPLER = "Use same sampler"
SAME_SCHEDULER = "Use same scheduler"

ListSource = Callable[[], Sequence[str]]


@dataclass
class WebuiInfo:
    """Where the choice lists come from; read whenever a schema or a job is
    resolved, so the lists follow the server state."""

    ad_model_list: ListSource
    sampler_names: ListSource
    scheduler_names: ListSource
    checkpoints_list: ListSource
    vae_list: ListSource

    @property
    def checkpoint_default(self) -> str | None:
        """The checkpoint dropdown's default: the first one (none when empty)."""

        return next(iter(self.checkpoints_list()), None)


def ordinal(n: int) -> str:
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def suffix(n: int, c: str = " ") -> str:
    return "" if n == 0 else c + ordinal(n + 1)


def param_name(attr: str, n: int) -> str:
    """The param of ``attr`` in tab ``n`` (the legacy elem_id suffix)."""

    return attr + suffix(n, "_")


def infotext_key(attr: str, n: int) -> str:
    return ALL_ARGS_NAMES[attr] + suffix(n)


ALL_ARGS_NAMES: dict[str, str] = dict(ALL_ARGS)
MAIN_PARAMS = ("ad_enable", "ad_skip_img2img")


def is_world_model(model: Any) -> bool:
    """YOLO-World detectors take class names (the legacy ``"-world"`` test)."""

    return isinstance(model, str) and "-world" in model


def world_flags(values: Mapping[str, Any], num_models: int) -> dict[str, dict]:
    """Patch entries setting the :data:`WORLD_FLAG` of each tab whose detector
    is in ``values``."""

    return {
        param_name(WORLD_FLAG, n): {"value": is_world_model(values[param_name("ad_model", n)])}
        for n in range(num_models)
        if param_name("ad_model", n) in values
    }


def param_order(num_models: int) -> tuple[str, ...]:
    """The positional order :func:`pack_args` reads."""

    return (
        *MAIN_PARAMS,
        *(param_name(attr, n) for n in range(num_models) for attr in ALL_ARGS.attrs),
        *(param_name(WORLD_FLAG, n) for n in range(num_models)),
    )


def pack_args(args: Sequence[Any]) -> tuple:
    """``(enable, skip_img2img, *model dicts)`` from the script's arguments.

    The form sends every tab's params as scalars (:func:`param_order`); these
    become one dict per tab and the trailing UI-only flags are dropped (scalars
    without the flags are accepted too). Arguments that already hold dicts (the
    A1111 API's ``alwayson_scripts``, scripts calling ADetailer) are kept as
    they are: the form params left at their defaults around them are not read."""

    args = tuple(args)
    if any(isinstance(arg, dict) for arg in args):
        return args
    width = len(ALL_ARGS)
    head, flat = args[: len(MAIN_PARAMS)], args[len(MAIN_PARAMS) :]
    # ALL_ARGS is longer than MAX_MODELS, so the two lengths never coincide
    count, rest = divmod(len(flat), width + 1)
    if not count or rest:
        count, rest = divmod(len(flat), width)
        if not count or rest:
            return args
    units = (dict(zip(ALL_ARGS.attrs, flat[start : start + width])) for start in range(0, count * width, width))
    return (*head, *units)


def _paste_enable(params: Mapping[str, Any]) -> Any:
    # Pasting a generation that used ADetailer switches it on (its infotext
    # has the models' keys, never "ADetailer enable")
    if (value := params.get("ADetailer enable")) is not None:
        return value
    return True if any(infotext_key("ad_model", n) in params for n in range(MAX_MODELS)) else None


def _paste_tab_enable(n: int) -> Callable[[Mapping[str, Any]], Any]:
    # An ADetailer infotext lists every tab it ran: the others are switched
    # off so the pasted generation runs exactly those passes
    def paste(params: Mapping[str, Any]) -> Any:
        if (value := params.get(infotext_key("ad_tab_enable", n))) is not None:
            return value
        if infotext_key("ad_model", n) in params:
            return True
        return False if any(infotext_key("ad_model", m) in params for m in range(MAX_MODELS)) else None

    return paste


def adui(num_models: int, is_img2img: bool, webui_info: WebuiInfo) -> ui.Node:
    """The whole panel."""

    return ui.Section(
        "ADetailer",
        enable=ui.Toggle("ad_enable", False, label="ADetailer", infotext="ADetailer enable", paste=_paste_enable),
        children=[
            ui.Row(
                ui.Toggle("ad_skip_img2img", False, label="Skip img2img", infotext="ADetailer skip img2img", hidden=not is_img2img, width="fill"),
                ui.Markdown(f"ver. {__version__}"),
            ),
            ui.Tabs(*(ui.Tab(ordinal(n + 1), _ui_group(n, webui_info)) for n in range(num_models))),
        ],
    )


class _Tab:
    """Names, infotext keys, conditions, and input builders for one model tab."""

    def __init__(self, n: int):
        self.n = n

    def __call__(self, attr: str) -> dict[str, Any]:
        return {"infotext": infotext_key(attr, self.n)}

    def name(self, attr: str) -> str:
        return param_name(attr, self.n)

    def on(self, attr: str) -> dict:
        return ui.param(self.name(attr))

    def toggle(self, attr: str, default: bool, label: str, **kw) -> ui.Toggle:
        return ui.Toggle(self.name(attr), default, label=label, infotext=infotext_key(attr, self.n), **kw)

    def slider(self, attr: str, lo, hi, default, step, label: str, **kw) -> ui.Slider:
        return ui.Slider(self.name(attr), lo, hi, default, step, label=label, infotext=infotext_key(attr, self.n), **kw)

    def choice(self, attr: str, choices, default, label: str, **kw) -> ui.Choice:
        return ui.Choice(self.name(attr), choices, default, label=label, infotext=infotext_key(attr, self.n), **kw)

    def text(self, attr: str, default: str, label: str, **kw) -> ui.Text:
        return ui.Text(self.name(attr), default, label=label, infotext=infotext_key(attr, self.n), **kw)

    def gated(self, flag: str, flag_default: bool, flag_label: str, child: ui.Node) -> ui.Column:
        return ui.Column(self.toggle(flag, flag_default, flag_label), child)


def _ui_group(n: int, webui_info: WebuiInfo) -> list[ui.Node]:
    t = _Tab(n)
    clip = is_installed("clip")
    classes_ph = (
        'Comma-separated class names to detect (e.g. "person,cat" ; default: COCO 80 classes)'
        if clip
        else "Detector Classes require Clip to be installed (https://github.com/ultralytics/CLIP.git)"
    )

    return [
        t.toggle("ad_tab_enable", n == 0, f"Enable {ordinal(n + 1)} Tab", paste=_paste_tab_enable(n)),
        ui.Row(
            t.choice("ad_model", lambda: ["None", *webui_info.ad_model_list()], "None", "ADetailer Detector", width="fill", on_change=MODEL_CHANGED_ACTION),
            ui.Button("Refresh models", REFRESH_ACTION, "tool"),
        ),
        # Follows the selected detector (also one found by Refresh later)
        ui.State(t.name(WORLD_FLAG), False, label="", submit=False),
        t.text("ad_model_classes", "", "Detector Classes", placeholder=classes_ph, lines=1, max_lines=1, visible_if=t.on(WORLD_FLAG), enabled_if=None if clip else False),
        t.text("ad_prompt", "", "ADetailer Prompt", lines=3, max_lines=6, placeholder="If blank, the original prompt is used", prompt=True),
        t.text("ad_negative_prompt", "", "ADetailer Negative Prompt", lines=3, max_lines=6, placeholder="If blank, the original negative prompt is used", prompt=True),
        ui.Group("Detection", [
            t.slider("ad_confidence", 0.0, 1.0, 0.3, 0.05, "Confidence Threshold"),
            ui.Row(
                t.slider("ad_mask_min_ratio", 0.0, 1.0, 0.0, 0.05, "Min Area Ratio"),
                t.slider("ad_mask_max_ratio", 0.0, 1.0, 1.0, 0.05, "Max Area Ratio"),
            ),
            ui.Row(
                t.slider("ad_mask_k", 0, 10, 0, 1, "Keep only the top n masks", info="0 for unlimited"),
                t.choice("ad_mask_filter_method", ["Area", "Confidence"], "Area", "Filter Method", style="radio"),
            ),
        ], open=False),
        ui.Group("Mask Preprocessing", [
            ui.Row(
                t.slider("ad_x_offset", -256, 256, 0, 4, "Offset: Right (+) / Left(-)"),
                t.slider("ad_y_offset", -256, 256, 0, 4, "Offset: Up (+) / Down (-)"),
                t.slider("ad_dilate_erode", -256, 256, 4, 4, "Mask: Dilation (+) / Erosion (-)"),
            ),
            t.choice("ad_mask_merge_invert", MASK_MERGE_INVERT, "None", "Masks Merge Mode", style="radio"),
        ], open=False),
        ui.Group("Inpaint Parameters", _inpainting(t, webui_info), open=False),
        ui.Group("ControlNet", [
            ui.Row(
                t.choice("ad_controlnet_module", get_cn_modules, "None", "ControlNet Module"),
                t.choice("ad_controlnet_model", get_cn_models, "None", "ControlNet Model"),
            ),
            ui.Row(
                t.slider("ad_controlnet_weight", 0.0, 1.0, 1.0, 0.05, "ControlNet Weight"),
                ui.RangeSlider(t.name("ad_controlnet_guidance_start_end"), 0.0, 1.0, (0.0, 1.0), 0.05, label="ControlNet Guidance Start/End", **t("ad_controlnet_guidance_start_end")),
            ),
        ], open=False, visible_if=None if CNET_AVAILABLE else False),
    ]


def _inpainting(t: _Tab, webui_info: WebuiInfo) -> list[ui.Node]:
    return [
        t.slider("ad_mask_blur", 0, 64, 4, 4, "Inpaint Mask Blur"),
        ui.Row(
            t.gated("ad_inpaint_only_masked", True, "Inpaint Only Masked", t.slider("ad_inpaint_only_masked_padding", 0, 256, 32, 4, "Only masked padding, pixels", visible_if=t.on("ad_inpaint_only_masked"))),
            t.gated("ad_use_noise_multiplier", False, "Use separate Noise Multiplier", t.slider("ad_noise_multiplier", 0.5, 1.5, 1.0, 0.05, "Adetailer Noise Multiplier", visible_if=t.on("ad_use_noise_multiplier"))),
        ),
        t.gated("ad_use_sampler", False, "Use different Sampler/Scheduler", ui.Row(
            t.choice("ad_sampler", lambda: [SAME_SAMPLER, *webui_info.sampler_names()], SAME_SAMPLER, "ADetailer Sampler"),
            t.choice("ad_scheduler", lambda: [SAME_SCHEDULER, *webui_info.scheduler_names()], SAME_SCHEDULER, "ADetailer Scheduler"),
            visible_if=t.on("ad_use_sampler"),
        )),
        t.gated("ad_use_inpaint_width_height", False, "Use separate Width/Height", ui.Row(
            t.slider("ad_inpaint_width", 64, 2048, 512, 64, "Inpaint Width"),
            t.slider("ad_inpaint_height", 64, 2048, 512, 64, "Inpaint Height"),
            visible_if=t.on("ad_use_inpaint_width_height"),
        )),
        ui.Row(
            t.gated("ad_use_steps", False, "Use separate Steps", t.slider("ad_steps", 1, 150, 20, 1, "ADetailer Steps", visible_if=t.on("ad_use_steps"))),
            t.gated("ad_use_cfg_scale", False, "Use separate CFG Scale", t.slider("ad_cfg_scale", 1.0, 24.0, 4.0, 0.5, "ADetailer CFG Scale", visible_if=t.on("ad_use_cfg_scale"))),
        ),
        ui.Row(
            t.gated("ad_use_checkpoint", False, "Use separate Checkpoint", t.choice("ad_checkpoint", lambda: list(webui_info.checkpoints_list()), lambda: webui_info.checkpoint_default, "ADetailer Checkpoint", same=ui.without_model_hash, visible_if=t.on("ad_use_checkpoint"))),
            t.gated("ad_use_vae", False, "Use separate VAE", t.choice("ad_vae", lambda: list(webui_info.vae_list()), "None", "ADetailer VAE", visible_if=t.on("ad_use_vae"))),
        ),
        ui.Row(
            t.toggle("ad_restore_face", False, "Restore Faces after ADetailer"),
            t.slider("ad_denoising_strength", 0.0, 1.0, 0.5, 0.05, "Inpaint Denoising Strength", width="fill"),
        ),
    ]
