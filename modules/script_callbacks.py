"""Extension callbacks (A1111 ``script_callbacks``).

Callbacks that only made sense while building the Gradio UI are gone:
``on_ui_tabs`` (extension tabs are ``remi.pages``), ``on_ui_train_tabs``,
``on_before_component`` / ``on_after_component`` (and the ``Script`` methods
of the same names). ``on_ui_settings`` and ``on_before_ui`` run before each
app is built; ``on_app_started`` receives ``demo=None``.
"""

from __future__ import annotations

import dataclasses
import inspect
import os
import sys
from typing import Any

from fastapi import FastAPI

from modules import errors, extensions, shared, timer, util


def report_exception(c, job):
    errors.report(f"Error executing callback {job} for {c.script}", exc_info=True)


@dataclasses.dataclass
class ImageSaveParams:
    image: Any
    p: Any
    filename: Any
    pnginfo: Any


@dataclasses.dataclass
class ExtraNoiseParams:
    noise: Any
    x: Any
    xi: Any


@dataclasses.dataclass
class CFGDenoiserParams:
    x: Any
    image_cond: Any
    sigma: Any
    sampling_step: Any
    total_sampling_steps: Any
    text_cond: Any
    text_uncond: Any
    denoiser: Any = None


@dataclasses.dataclass
class CFGDenoisedParams:
    x: Any
    sampling_step: Any
    total_sampling_steps: Any
    inner_model: Any


@dataclasses.dataclass
class AfterCFGCallbackParams:
    x: Any
    sampling_step: Any
    total_sampling_steps: Any


@dataclasses.dataclass
class ImageGridLoopParams:
    imgs: Any
    cols: Any
    rows: Any


@dataclasses.dataclass
class BeforeTokenCounterParams:
    prompt: str
    steps: int
    styles: list
    is_positive: bool = True


@dataclasses.dataclass
class ScriptCallback:
    script: str
    callback: Any
    name: str = "unnamed"


def caller_filename():
    frame = sys._getframe(1)
    while frame is not None:
        filename = inspect.getsourcefile(frame) or inspect.getfile(frame)
        if filename != __file__:
            return filename
        frame = frame.f_back
    return "unknown file"


def add_callback(callbacks, fun, *, name=None, category="unknown", filename=None):
    if filename is None:
        filename = caller_filename()

    extension = extensions.find_extension(filename)
    extension_name = extension.canonical_name if extension else "base"

    callback_name = f"{extension_name}/{os.path.basename(filename)}/{category}"
    if name is not None:
        callback_name += f"/{name}"

    unique_callback_name = callback_name
    for index in range(1000):
        if not any(x.name == unique_callback_name for x in callbacks):
            break
        unique_callback_name = f"{callback_name}-{index + 1}"

    callbacks.append(ScriptCallback(filename, fun, unique_callback_name))


def sort_callbacks(category, unordered_callbacks, *, enable_user_sort=True):
    callbacks = unordered_callbacks.copy()
    callback_lookup = {x.name: x for x in callbacks}

    order_instructions: dict[str, list[Any]] = {}
    for extension in extensions.extensions:
        for order_instruction in extension.metadata.list_callback_order_instructions():
            if order_instruction.name in callback_lookup:
                order_instructions.setdefault(order_instruction.name, []).append(order_instruction)

    if order_instructions:
        dependencies = {callback.name: [] for callback in callbacks}
        for callback in callbacks:
            for order_instruction in order_instructions.get(callback.name, []):
                for after in order_instruction.after:
                    if after in callback_lookup:
                        dependencies[callback.name].append(after)
                for before in order_instruction.before:
                    if before in callback_lookup:
                        dependencies[before].append(callback.name)
        callbacks = [callback_lookup[x] for x in util.topological_sort(dependencies)]

    if enable_user_sort:
        for name in reversed(getattr(shared.opts, "prioritized_callbacks_" + category, [])):
            index = next((i for i, callback in enumerate(callbacks) if callback.name == name), None)
            if index is not None:
                callbacks.insert(0, callbacks.pop(index))

    return callbacks


def ordered_callbacks(category, unordered_callbacks=None, *, enable_user_sort=True):
    if unordered_callbacks is None:
        unordered_callbacks = callback_map.get("callbacks_" + category, [])

    if not enable_user_sort:
        return sort_callbacks(category, unordered_callbacks, enable_user_sort=False)

    callbacks = ordered_callbacks_map.get(category)
    if callbacks is not None and len(callbacks) == len(unordered_callbacks):
        return callbacks

    callbacks = sort_callbacks(category, unordered_callbacks)
    ordered_callbacks_map[category] = callbacks
    return callbacks


def enumerate_callbacks():
    for category, callbacks in callback_map.items():
        if category.startswith("callbacks_"):
            category = category[10:]
        yield category, callbacks


_CATEGORIES = (
    "app_started",
    "model_loaded",
    "ui_settings",
    "before_image_saved",
    "image_saved",
    "extra_noise",
    "cfg_denoiser",
    "cfg_denoised",
    "cfg_after_cfg",
    "image_grid",
    "infotext_pasted",
    "script_unloaded",
    "before_ui",
    "on_reload",
    "list_optimizers",
    "list_unets",
    "before_token_counter",
)

callback_map = {f"callbacks_{category}": [] for category in _CATEGORIES}
ordered_callbacks_map = {}


def clear_callbacks():
    for callback_list in callback_map.values():
        callback_list.clear()
    ordered_callbacks_map.clear()


def _dispatch(category: str, job: str, *args: Any, reverse: bool = False, record_startup: bool = False) -> None:
    items = ordered_callbacks(category)
    for c in (reversed(items) if reverse else items):
        try:
            c.callback(*args)
            if record_startup:
                timer.startup_timer.record(os.path.basename(c.script))
        except Exception:
            report_exception(c, job)


def _collect(category: str) -> list[Any]:
    res: list[Any] = []
    _dispatch(category, category, res)
    return res


def app_started_callback(demo: None, app: FastAPI):
    _dispatch("app_started", "app_started_callback", demo, app, record_startup=True)


def app_reload_callback():
    _dispatch("on_reload", "callbacks_on_reload")


def model_loaded_callback(sd_model):
    _dispatch("model_loaded", "model_loaded_callback", sd_model)


def ui_settings_callback():
    _dispatch("ui_settings", "ui_settings_callback")


def before_image_saved_callback(params: ImageSaveParams):
    _dispatch("before_image_saved", "before_image_saved_callback", params)


def image_saved_callback(params: ImageSaveParams):
    _dispatch("image_saved", "image_saved_callback", params)


def extra_noise_callback(params: ExtraNoiseParams):
    _dispatch("extra_noise", "callbacks_extra_noise", params)


def cfg_denoiser_callback(params: CFGDenoiserParams):
    _dispatch("cfg_denoiser", "cfg_denoiser_callback", params)


def cfg_denoised_callback(params: CFGDenoisedParams):
    _dispatch("cfg_denoised", "cfg_denoised_callback", params)


def cfg_after_cfg_callback(params: AfterCFGCallbackParams):
    _dispatch("cfg_after_cfg", "cfg_after_cfg_callback", params)


def image_grid_callback(params: ImageGridLoopParams):
    _dispatch("image_grid", "image_grid", params)


def infotext_pasted_callback(infotext: str, params: dict[str, Any]):
    _dispatch("infotext_pasted", "infotext_pasted", infotext, params)


def script_unloaded_callback():
    _dispatch("script_unloaded", "script_unloaded", reverse=True)


def before_ui_callback():
    _dispatch("before_ui", "before_ui", reverse=True)


def list_optimizers_callback():
    return _collect("list_optimizers")


def list_unets_callback():
    return _collect("list_unets")


def before_token_counter_callback(params: BeforeTokenCounterParams):
    _dispatch("before_token_counter", "before_token_counter", params)


def _remove_matching(predicate):
    for container in (callback_map, ordered_callbacks_map):
        for callback_list in container.values():
            callback_list[:] = [cb for cb in callback_list if not predicate(cb)]


def remove_current_script_callbacks():
    filename = caller_filename()
    if filename != "unknown file":
        _remove_matching(lambda cb: cb.script == filename)


def remove_callbacks_for_function(callback_func):
    _remove_matching(lambda cb: cb.callback == callback_func)


def _make_registrar(category: str, fn_name: str, doc: str):
    def registrar(callback, *, name=None):
        add_callback(callback_map["callbacks_" + category], callback, name=name, category=category)

    registrar.__name__ = registrar.__qualname__ = fn_name
    registrar.__doc__ = doc
    return registrar


on_app_started = _make_registrar("app_started", "on_app_started", "Called when the server starts with (demo=None, app=FastAPI).")
on_before_reload = _make_registrar("on_reload", "on_before_reload", "Called just before the server reloads.")
on_model_loaded = _make_registrar("model_loaded", "on_model_loaded", "Called when a model is created or reloaded with (sd_model).")
on_ui_settings = _make_registrar("ui_settings", "on_ui_settings", "Called before the settings schema is built to register OptionInfo entries.")
on_before_image_saved = _make_registrar("before_image_saved", "on_before_image_saved", "Called before saving an image with (ImageSaveParams).")
on_image_saved = _make_registrar("image_saved", "on_image_saved", "Called after saving an image with (ImageSaveParams).")
on_extra_noise = _make_registrar("extra_noise", "on_extra_noise", "Called before adding extra noise in img2img/hires with (ExtraNoiseParams).")
on_cfg_denoiser = _make_registrar("cfg_denoiser", "on_cfg_denoiser", "Called inside k-diffusion cfg_denoiser with (CFGDenoiserParams).")
on_cfg_denoised = _make_registrar("cfg_denoised", "on_cfg_denoised", "Called after k-diffusion denoising step with (CFGDenoisedParams).")
on_cfg_after_cfg = _make_registrar("cfg_after_cfg", "on_cfg_after_cfg", "Called after CFG calculation with (AfterCFGCallbackParams).")
on_image_grid = _make_registrar("image_grid", "on_image_grid", "Called before making an image grid with (ImageGridLoopParams).")
on_infotext_pasted = _make_registrar("infotext_pasted", "on_infotext_pasted", "Called before applying an infotext with (infotext, params).")
on_script_unloaded = _make_registrar("script_unloaded", "on_script_unloaded", "Called before scripts unload to revert hooks or patches.")
on_before_ui = _make_registrar("before_ui", "on_before_ui", "Called before the app is built (startup and reload).")
on_list_optimizers = _make_registrar("list_optimizers", "on_list_optimizers", "Called to collect cross-attention SdOptimization entries.")
on_list_unets = _make_registrar("list_unets", "on_list_unets", "Called to collect alternative SdUnetOption entries.")
on_before_token_counter = _make_registrar("before_token_counter", "on_before_token_counter", "Called before token counting with (BeforeTokenCounterParams).")
