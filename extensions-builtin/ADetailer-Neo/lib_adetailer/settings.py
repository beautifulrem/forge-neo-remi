"""Settings registration for ADetailer."""

from __future__ import annotations

from lib_adetailer.args import (
    BBOX_SORTBY,
    INPAINT_BBOX_MATCH_MODES,
    SCRIPT_DEFAULT,
    InpaintBBoxMatchMode,
)
from lib_adetailer.ui import MAX_MODELS

from modules import shared
from remi import ui

DEFAULT_MAX_MODELS = 4
"""The ``ad_max_models`` default (also before on_ui_settings registers it)."""


def on_ui_settings() -> None:
    section = {"section": ("ADetailer", "ADetailer"), "category_id": "postprocessing"}

    def add(key, default, label, component=None, component_args=None, *, info=(), choice_info=None, reload_ui=False, restrict_dir=False):
        args = {**(component_args or {}), **shared.hide_dirs} if restrict_dir else component_args
        opt = shared.OptionInfo(default, label, component, args, **section)
        for text in info:
            opt = opt.info(text)
        if choice_info:
            opt = opt.choice_info(choice_info)
        if reload_ui:
            opt = opt.needs_reload_ui()
        shared.opts.add_option(key, opt)
        if restrict_dir and isinstance(getattr(shared.opts, "restricted_opts", None), set):
            shared.opts.restricted_opts.add(key)

    add("ad_max_models", DEFAULT_MAX_MODELS, "Max Tabs", ui.Slider, {"minimum": 1, "maximum": MAX_MODELS, "step": 1}, reload_ui=True)
    add(
        "ad_extra_models_dir", "", "Extra paths to scan ADetailer models separated by vertical bars",
        ui.Text, {"placeholder": "path/to/models|another/path/to/models"},
        info=("<b>i.e.</b> <code> | </code> ",), reload_ui=True, restrict_dir=True,
    )
    add("ad_save_images_dir", "", "Output directory for ADetailer images", ui.Text, restrict_dir=True)
    add("ad_save_previews", False, "Save mask previews")
    add("ad_save_images_before", False, "Save images before ADetailer")
    add("ad_only_selected_scripts", True, "Apply only selected scripts to ADetailer")
    add("ad_script_names", SCRIPT_DEFAULT, "Names of Script to apply to ADetailer", ui.Text, {"placeholder": "comma-separated list of script names"})
    add("ad_bbox_sortby", "None", "Sort bounding boxes by", ui.Choice, {"choices": BBOX_SORTBY, "style": "radio"})
    add("ad_same_seed_for_each_tab", False, "Use the same Seed for every tab")
    add(
        "ad_dynamic_denoise_power", 0, "Power Scaling for Dynamic Denoising Strength",
        ui.Slider, {"minimum": -10, "maximum": 10, "step": 0.05},
        info=(
            "Smaller areas get higher denoising, vice versa",
            'Maximum denoising strength is set by "Inpaint denoising strength"',
            "0 = disabled; 1 = linear; 2 - 4 = recommended",
        ),
    )
    add("ad_hd_yolo", False, "Use 1024x1024 resolution for Ultralytics models", info=("default is 640x640",))
    add(
        "ad_match_inpaint_bbox_size", InpaintBBoxMatchMode.STRICT.value,
        "Automatically match the inpainting resolution to the size of bounding box",
        ui.Choice, {"choices": INPAINT_BBOX_MATCH_MODES, "style": "radio"},
        info=('only affects when "Use separate Width/Height" is off',),
        choice_info={
            InpaintBBoxMatchMode.OFF.value: "Use the original generation resolution",
            InpaintBBoxMatchMode.STRICT.value: "Use the bounding box aspect ratio at 1 MP",
            InpaintBBoxMatchMode.FREE.value: "Use the bounding box aspect ratio at the original resolution",
        },
    )
