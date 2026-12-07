"""X/Y/Z Grid axis registration for ADetailer."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

from modules import scripts
from modules.sd_samplers import all_samplers as ALL_SAMPLERS
from modules.sd_schedulers import schedulers as ALL_SCHEDULERS

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessingImg2Img as P


class PromptSR(NamedTuple):
    s: str
    r: str


def set_value(p: "P", x: Any, xs: list[Any], *, field: str) -> None:
    if not hasattr(p, "_ad_xyz"):
        p._ad_xyz = {}
    p._ad_xyz[field] = x


def search_and_replace_prompt(p: "P", x: str, xs: list[str], *, replace_main: bool) -> None:
    if replace_main:
        p.prompt = p.prompt.replace(xs[0], x)
        p.negative_prompt = p.negative_prompt.replace(xs[0], x)

    if not hasattr(p, "_ad_xyz_prompt_sr"):
        p._ad_xyz_prompt_sr = []
    p._ad_xyz_prompt_sr.append(PromptSR(s=xs[0], r=x))


def _grid_reference():
    for data in scripts.scripts_data:
        if data.script_class.__module__ in (
            "scripts.xyz_grid",
            "xyz_grid.py",
        ) and hasattr(data, "module"):
            return data.module

    raise SystemError("Could not find X/Y/Z Plot...")


def make_axis_on_xyz_grid(
    model_choices: Callable[[], list[str]],
    cn_model_choices: Callable[[], list[str]],
) -> None:
    xyz_grid = _grid_reference()
    if any(x.label.startswith("[ADetailer]") for x in xyz_grid.axis_options):
        return

    xyz_samplers = [sampler.name for sampler in ALL_SAMPLERS]
    xyz_schedulers = [scheduler.label for scheduler in ALL_SCHEDULERS]

    specs = (
        ("[ADetailer] ADetailer Detector", str, partial(set_value, field="ad_model"), model_choices),
        ("[ADetailer] ADetailer Prompt", str, partial(set_value, field="ad_prompt"), None),
        ("[ADetailer] ADetailer Negative Prompt", str, partial(set_value, field="ad_negative_prompt"), None),
        ("[ADetailer] Prompt S/R", str, partial(search_and_replace_prompt, replace_main=False), None),
        ("[ADetailer] Prompt S/R (+ main prompt)", str, partial(search_and_replace_prompt, replace_main=True), None),
        ("[ADetailer] Mask Dilation / Erosion", int, partial(set_value, field="ad_dilate_erode"), None),
        ("[ADetailer] Inpaint Denoising Strength", float, partial(set_value, field="ad_denoising_strength"), None),
        ("[ADetailer] CFG Scale", float, partial(set_value, field="ad_cfg_scale"), None),
        ("[ADetailer] Inpaint Only Masked", str, partial(set_value, field="ad_inpaint_only_masked"), lambda: ["True", "False"]),
        ("[ADetailer] Inpaint Only masked padding", int, partial(set_value, field="ad_inpaint_only_masked_padding"), None),
        ("[ADetailer] ADetailer Sampler", str, partial(set_value, field="ad_sampler"), lambda: xyz_samplers),
        ("[ADetailer] ADetailer Scheduler", str, partial(set_value, field="ad_scheduler"), lambda: xyz_schedulers),
        ("[ADetailer] Noise Multiplier", float, partial(set_value, field="ad_noise_multiplier"), None),
        ("[ADetailer] ControlNet Model", str, partial(set_value, field="ad_controlnet_model"), cn_model_choices),
    )

    xyz_grid.axis_options.extend(
        xyz_grid.AxisOption(label, kind, fn, choices=choices) if choices is not None else xyz_grid.AxisOption(label, kind, fn)
        for label, kind, fn, choices in specs
    )
