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
    args = {"section": ("ADetailer", "ADetailer"), "category_id": "postprocessing"}

    shared.opts.add_option(
        "ad_max_models",
        shared.OptionInfo(
            default=DEFAULT_MAX_MODELS,
            label="Max Tabs",
            component=ui.Slider,
            component_args={"minimum": 1, "maximum": MAX_MODELS, "step": 1},
            **args,
        ).needs_reload_ui(),
    )

    shared.opts.add_option(
        "ad_extra_models_dir",
        shared.OptionInfo(
            default="",
            label="Extra paths to scan ADetailer models separated by vertical bars",
            component=ui.Text,
            component_args={"placeholder": "path/to/models|another/path/to/models"},
            **args,
        )
        .info("<b>i.e.</b> <code> | </code> ")
        .needs_reload_ui(),
    )

    shared.opts.add_option(
        "ad_save_images_dir",
        shared.OptionInfo(
            default="",
            label="Output directory for ADetailer images",
            component=ui.Text,
            **args,
        ),
    )

    shared.opts.add_option(
        "ad_save_previews",
        shared.OptionInfo(False, label="Save mask previews", **args),
    )

    shared.opts.add_option(
        "ad_save_images_before",
        shared.OptionInfo(False, label="Save images before ADetailer", **args),
    )

    shared.opts.add_option(
        "ad_only_selected_scripts",
        shared.OptionInfo(
            True,
            label="Apply only selected scripts to ADetailer",
            **args,
        ),
    )

    shared.opts.add_option(
        "ad_script_names",
        shared.OptionInfo(
            default=SCRIPT_DEFAULT,
            label="Names of Script to apply to ADetailer",
            component=ui.Text,
            component_args={"placeholder": "comma-separated list of script names"},
            **args,
        ),
    )

    shared.opts.add_option(
        "ad_bbox_sortby",
        shared.OptionInfo(
            default="None",
            label="Sort bounding boxes by",
            component=ui.Choice,
            component_args={"choices": BBOX_SORTBY, "style": "radio"},
            **args,
        ),
    )

    shared.opts.add_option(
        "ad_same_seed_for_each_tab",
        shared.OptionInfo(False, label="Use the same Seed for every tab", **args),
    )

    shared.opts.add_option(
        "ad_dynamic_denoise_power",
        shared.OptionInfo(
            default=0,
            label="Power Scaling for Dynamic Denoising Strength",
            component=ui.Slider,
            component_args={"minimum": -10, "maximum": 10, "step": 0.05},
            **args,
        )
        .info("Smaller areas get higher denoising, vice versa")
        .info('Maximum denoising strength is set by "Inpaint denoising strength"')
        .info("0 = disabled; 1 = linear; 2 - 4 = recommended"),
    )

    shared.opts.add_option(
        "ad_hd_yolo",
        shared.OptionInfo(
            False,
            label="Use 1024x1024 resolution for Ultralytics models",
            **args,
        ).info("default is 640x640"),
    )

    shared.opts.add_option(
        "ad_match_inpaint_bbox_size",
        shared.OptionInfo(
            default=InpaintBBoxMatchMode.STRICT.value,
            component=ui.Choice,
            component_args={"choices": INPAINT_BBOX_MATCH_MODES, "style": "radio"},
            label="Automatically match the inpainting resolution to the size of bounding box",
            **args,
        )
        .info('only affects when "Use separate Width/Height" is off')
        .choice_info(
            {
                InpaintBBoxMatchMode.OFF.value: "Use the original generation resolution",
                InpaintBBoxMatchMode.STRICT.value: "Use the bounding box aspect ratio at 1 MP",
                InpaintBBoxMatchMode.FREE.value: "Use the bounding box aspect ratio at the original resolution",
            }
        ),
    )
