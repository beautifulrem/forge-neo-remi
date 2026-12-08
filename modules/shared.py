import contextlib
import os
import sys
import threading
from typing import TYPE_CHECKING

from backend import memory_management
from modules import options, shared_cmd_options, shared_items, util
from modules.paths_internal import data_path, extensions_builtin_dir, extensions_dir, models_path, script_path  # noqa: F401

if TYPE_CHECKING:
    from backend.diffusion_engine.base import ForgeDiffusionEngine
    from modules import face_restoration, shared_state, shared_total_tqdm, styles, upscaler

cmd_opts = shared_cmd_options.cmd_opts
parser = shared_cmd_options.parser

batch_cond_uncond = True  # shared.opts.batch_cond_uncond
parallel_processing_allowed = True
styles_filename = cmd_opts.styles_file = cmd_opts.styles_file if len(cmd_opts.styles_file) > 0 else [os.path.join(data_path, "styles.csv"), os.path.join(data_path, "styles_integrated.csv")]
config_filename = cmd_opts.ui_settings_file
hide_dirs = {"visible": not cmd_opts.hide_ui_dir_config}

device: str = None

xformers_available = memory_management.xformers_enabled()

state: "shared_state.State" = None

prompt_styles: "styles.StyleDatabase" = None

face_restorers: list["face_restoration.FaceRestoration"] = []

options_templates: dict = None
opts: options.Options = None
restricted_opts: set[str] = None

sd_model: "ForgeDiffusionEngine" = None

tab_names: list[str] = []

latent_upscale_default_mode = "Latent"
latent_upscale_modes = {
    "Latent": {"mode": "bilinear", "antialias": False},
    "Latent (antialiased)": {"mode": "bilinear", "antialias": True},
    "Latent (bicubic)": {"mode": "bicubic", "antialias": False},
    "Latent (bicubic antialiased)": {"mode": "bicubic", "antialias": True},
    "Latent (nearest)": {"mode": "nearest", "antialias": False},
    "Latent (nearest-exact)": {"mode": "nearest-exact", "antialias": False},
}

sd_upscalers: list["upscaler.Upscaler"] = []

progress_print_out = sys.stdout

total_tqdm: "shared_total_tqdm.TotalTQDM" = None

options_section = options.options_section
OptionInfo = options.OptionInfo
OptionHTML = options.OptionHTML
OptionMarkdown = options.OptionMarkdown

natural_sort_key = util.natural_sort_key
listfiles = util.listfiles
walk_files = util.walk_files

list_checkpoint_tiles = shared_items.list_checkpoint_tiles
refresh_checkpoints = shared_items.refresh_checkpoints
list_samplers = shared_items.list_samplers

hf_endpoint = os.getenv("HF_ENDPOINT", "https://huggingface.co")


def register_option(
    key: str,
    default,
    label: str,
    component=None,
    component_args=None,
    *,
    section,
    category_id: str | None = None,
    info=(),
    choice_info=None,
    reload_ui: bool = False,
    restrict_dir: bool = False,
):
    """Register a setting on ``shared.opts`` with optional ``hide_dirs`` / ``restricted_opts`` handling."""

    args = {**(component_args or {}), **hide_dirs} if restrict_dir else component_args
    kw = {"section": section}
    if category_id is not None:
        kw["category_id"] = category_id
    opt = OptionInfo(default, label, component, args, **kw)
    for text in (info,) if isinstance(info, str) else (info or ()):
        if text:
            opt = opt.info(text)
    if choice_info:
        opt = opt.choice_info(choice_info)
    if reload_ui:
        opt = opt.needs_reload_ui()
    opts.add_option(key, opt)
    if restrict_dir and isinstance(getattr(opts, "restricted_opts", None), set):
        opts.restricted_opts.add(key)
    return opt


_TOTAL_TQDM_PAUSE_LOCK = threading.Lock()
_TOTAL_TQDM_PAUSE_DEPTH = 0
_TOTAL_TQDM_PREV = object()
_TOTAL_TQDM_UNSET = _TOTAL_TQDM_PREV


@contextlib.contextmanager
def pause_total_tqdm():
    """Temporarily disable ``opts.data["multiple_tqdm"]`` without clearing ``opts.data``."""
    global _TOTAL_TQDM_PAUSE_DEPTH, _TOTAL_TQDM_PREV
    data = getattr(opts, "data", None)
    if not isinstance(data, dict):
        yield
        return
    with _TOTAL_TQDM_PAUSE_LOCK:
        if _TOTAL_TQDM_PAUSE_DEPTH == 0:
            _TOTAL_TQDM_PREV = data.get("multiple_tqdm", _TOTAL_TQDM_UNSET)
            data["multiple_tqdm"] = False
        _TOTAL_TQDM_PAUSE_DEPTH += 1
    try:
        yield
    finally:
        with _TOTAL_TQDM_PAUSE_LOCK:
            _TOTAL_TQDM_PAUSE_DEPTH -= 1
            if _TOTAL_TQDM_PAUSE_DEPTH == 0:
                if _TOTAL_TQDM_PREV is _TOTAL_TQDM_UNSET:
                    data.pop("multiple_tqdm", None)
                else:
                    data["multiple_tqdm"] = _TOTAL_TQDM_PREV
                _TOTAL_TQDM_PREV = _TOTAL_TQDM_UNSET

