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
from typing import TYPE_CHECKING, Any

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


def _make_dispatcher(category: str, fn_name: str, job: str, params: tuple[str, ...] = (), *, reverse: bool = False, record_startup: bool = False, collect: bool = False):
    sig = inspect.Signature(
        [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in params]
    )
    if collect:
        def dispatcher():
            return _collect(category)
    else:
        def dispatcher(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            _dispatch(category, job, *bound.args, reverse=reverse, record_startup=record_startup)

    dispatcher.__name__ = dispatcher.__qualname__ = fn_name
    setattr(dispatcher, "__signature__", sig)
    return dispatcher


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


_CALLBACK_SPECS = (
    # (category, callback_fn, job, params, flags, on_fn, doc)
    ("app_started", "app_started_callback", "app_started_callback", ("demo", "app"), {"record_startup": True}, "on_app_started", "Called when the server starts with (demo=None, app=FastAPI)."),
    ("on_reload", "app_reload_callback", "callbacks_on_reload", (), {}, "on_before_reload", "Called just before the server reloads."),
    ("model_loaded", "model_loaded_callback", "model_loaded_callback", ("sd_model",), {}, "on_model_loaded", "Called when a model is created or reloaded with (sd_model)."),
    ("ui_settings", "ui_settings_callback", "ui_settings_callback", (), {}, "on_ui_settings", "Called before the settings schema is built to register OptionInfo entries."),
    ("before_image_saved", "before_image_saved_callback", "before_image_saved_callback", ("params",), {}, "on_before_image_saved", "Called before saving an image with (ImageSaveParams)."),
    ("image_saved", "image_saved_callback", "image_saved_callback", ("params",), {}, "on_image_saved", "Called after saving an image with (ImageSaveParams)."),
    ("extra_noise", "extra_noise_callback", "callbacks_extra_noise", ("params",), {}, "on_extra_noise", "Called before adding extra noise in img2img/hires with (ExtraNoiseParams)."),
    ("cfg_denoiser", "cfg_denoiser_callback", "cfg_denoiser_callback", ("params",), {}, "on_cfg_denoiser", "Called inside k-diffusion cfg_denoiser with (CFGDenoiserParams)."),
    ("cfg_denoised", "cfg_denoised_callback", "cfg_denoised_callback", ("params",), {}, "on_cfg_denoised", "Called after k-diffusion denoising step with (CFGDenoisedParams)."),
    ("cfg_after_cfg", "cfg_after_cfg_callback", "cfg_after_cfg_callback", ("params",), {}, "on_cfg_after_cfg", "Called after CFG calculation with (AfterCFGCallbackParams)."),
    ("image_grid", "image_grid_callback", "image_grid", ("params",), {}, "on_image_grid", "Called before making an image grid with (ImageGridLoopParams)."),
    ("infotext_pasted", "infotext_pasted_callback", "infotext_pasted", ("infotext", "params"), {}, "on_infotext_pasted", "Called before applying an infotext with (infotext, params)."),
    ("script_unloaded", "script_unloaded_callback", "script_unloaded", (), {"reverse": True}, "on_script_unloaded", "Called before scripts unload to revert hooks or patches."),
    ("before_ui", "before_ui_callback", "before_ui", (), {"reverse": True}, "on_before_ui", "Called before the app is built (startup and reload)."),
    ("list_optimizers", "list_optimizers_callback", "list_optimizers", (), {"collect": True}, "on_list_optimizers", "Called to collect cross-attention SdOptimization entries."),
    ("list_unets", "list_unets_callback", "list_unets", (), {"collect": True}, "on_list_unets", "Called to collect alternative SdUnetOption entries."),
    ("before_token_counter", "before_token_counter_callback", "before_token_counter", ("params",), {}, "on_before_token_counter", "Called before token counting with (BeforeTokenCounterParams)."),
)

for _cat, _cb_fn, _job, _params, _flags, _on_fn, _doc in _CALLBACK_SPECS:
    globals()[_cb_fn] = _make_dispatcher(_cat, _cb_fn, _job, _params, **_flags)
    globals()[_on_fn] = _make_registrar(_cat, _on_fn, _doc)


if TYPE_CHECKING:
    from typing import Callable

    def app_started_callback(demo: Any, app: Any) -> None: ...
    def on_app_started(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def app_reload_callback() -> None: ...
    def on_before_reload(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def model_loaded_callback(sd_model: Any) -> None: ...
    def on_model_loaded(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def ui_settings_callback() -> None: ...
    def on_ui_settings(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def before_image_saved_callback(params: ImageSaveParams) -> None: ...
    def on_before_image_saved(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def image_saved_callback(params: ImageSaveParams) -> None: ...
    def on_image_saved(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def extra_noise_callback(params: ExtraNoiseParams) -> None: ...
    def on_extra_noise(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def cfg_denoiser_callback(params: CFGDenoiserParams) -> None: ...
    def on_cfg_denoiser(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def cfg_denoised_callback(params: CFGDenoisedParams) -> None: ...
    def on_cfg_denoised(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def cfg_after_cfg_callback(params: AfterCFGCallbackParams) -> None: ...
    def on_cfg_after_cfg(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def image_grid_callback(params: ImageGridLoopParams) -> None: ...
    def on_image_grid(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def infotext_pasted_callback(infotext: str, params: dict[str, Any]) -> None: ...
    def on_infotext_pasted(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def script_unloaded_callback() -> None: ...
    def on_script_unloaded(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def before_ui_callback() -> None: ...
    def on_before_ui(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def list_optimizers_callback() -> list[Any]: ...
    def on_list_optimizers(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def list_unets_callback() -> list[Any]: ...
    def on_list_unets(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
    def before_token_counter_callback(params: BeforeTokenCounterParams) -> None: ...
    def on_before_token_counter(callback: Callable[..., Any], *, name: str | None = None) -> None: ...
