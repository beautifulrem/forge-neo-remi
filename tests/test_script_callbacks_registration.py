"""Callback registration (``modules/script_callbacks.py``): upstream f5292b0f
finds the registering file by walking frames (``caller_filename()``) instead
of ``inspect.stack()``. The callback's file, its name and
``remove_current_script_callbacks()`` must still point at the script that
registered it, not at ``script_callbacks.py`` or a helper in it."""

import importlib.util
import inspect
import os

import pytest

SCRIPT = """
from modules import script_callbacks


def on_model_loaded(sd_model):
    pass


def on_image_saved(params):
    pass


def register():
    script_callbacks.on_model_loaded(on_model_loaded)
    script_callbacks.on_model_loaded(on_model_loaded, name="second")
    script_callbacks.on_image_saved(on_image_saved)


def unregister():
    script_callbacks.remove_current_script_callbacks()
"""


@pytest.fixture
def script(tmp_path):
    from modules import script_callbacks

    path = tmp_path / "my_script.py"
    path.write_text(SCRIPT, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("my_script_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    for function in (module.on_model_loaded, module.on_image_saved):
        script_callbacks.remove_callbacks_for_function(function)


def _mine(category, module):
    from modules import script_callbacks

    return [c for c in script_callbacks.callback_map[f"callbacks_{category}"] if c.callback in (module.on_model_loaded, module.on_image_saved)]


def test_caller_filename_is_the_first_frame_outside_the_module():
    from modules import script_callbacks

    assert os.path.samefile(script_callbacks.caller_filename(), __file__)


def test_callbacks_record_the_registering_script(script):
    script.register()

    loaded = _mine("model_loaded", script)
    assert [os.path.basename(c.script) for c in loaded] == ["my_script.py", "my_script.py"]
    assert os.path.samefile(loaded[0].script, script.__file__)
    assert [c.name for c in loaded] == ["base/my_script.py/model_loaded", "base/my_script.py/model_loaded/second"]
    script.register()  # the same names again get a suffix
    assert [c.name for c in _mine("model_loaded", script)][2:] == ["base/my_script.py/model_loaded-1", "base/my_script.py/model_loaded/second-1"]


def test_remove_current_script_callbacks_removes_only_the_callers(script):
    from modules import script_callbacks

    def other(sd_model):
        pass

    script.register()
    script_callbacks.on_model_loaded(other)  # registered from this test file
    try:
        script_callbacks.ordered_callbacks("model_loaded")  # fills the ordered cache too
        script.unregister()
        assert _mine("model_loaded", script) == [] and _mine("image_saved", script) == []
        assert all(c.callback not in (script.on_model_loaded, script.on_image_saved) for c in script_callbacks.ordered_callbacks("model_loaded"))
        assert [c.callback for c in script_callbacks.callback_map["callbacks_model_loaded"] if c.callback is other] == [other]
    finally:
        script_callbacks.remove_callbacks_for_function(other)


_PARAMETERIZED_DISPATCHERS = [
    ("app_started_callback", "on_app_started", ("demo", "app")),
    ("model_loaded_callback", "on_model_loaded", ("sd_model",)),
    ("before_image_saved_callback", "on_before_image_saved", ("params",)),
    ("image_saved_callback", "on_image_saved", ("params",)),
    ("extra_noise_callback", "on_extra_noise", ("params",)),
    ("cfg_denoiser_callback", "on_cfg_denoiser", ("params",)),
    ("cfg_denoised_callback", "on_cfg_denoised", ("params",)),
    ("cfg_after_cfg_callback", "on_cfg_after_cfg", ("params",)),
    ("image_grid_callback", "on_image_grid", ("params",)),
    ("infotext_pasted_callback", "on_infotext_pasted", ("infotext", "params")),
    ("before_token_counter_callback", "on_before_token_counter", ("params",)),
]

_ZERO_ARG_DISPATCHERS = [
    ("app_reload_callback", "on_before_reload", False),
    ("ui_settings_callback", "on_ui_settings", False),
    ("script_unloaded_callback", "on_script_unloaded", False),
    ("before_ui_callback", "on_before_ui", False),
    ("list_optimizers_callback", "on_list_optimizers", True),
    ("list_unets_callback", "on_list_unets", True),
]


@pytest.mark.parametrize(("dispatcher_name", "registrar_name", "param_names"), _PARAMETERIZED_DISPATCHERS)
def test_parameterized_dispatcher_signatures_and_keyword_binding(dispatcher_name, registrar_name, param_names):
    from modules import script_callbacks

    dispatcher = getattr(script_callbacks, dispatcher_name)
    registrar = getattr(script_callbacks, registrar_name)

    sig = inspect.signature(dispatcher)
    assert tuple(sig.parameters) == param_names
    assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in sig.parameters.values())

    received = []

    def handler(*args):
        received.append(args)

    registrar(handler)
    try:
        # Keyword invocation using v0.0.1 parameter names (including reversed order for multi-arg dispatchers)
        kw_values = {name: f"kw-{name}" for name in reversed(param_names)}
        dispatcher(**kw_values)
        expected_kw = tuple(f"kw-{name}" for name in param_names)
        assert received[-1] == expected_kw

        # Positional invocation continues to work identically
        pos_values = tuple(f"pos-{name}" for name in param_names)
        dispatcher(*pos_values)
        assert received[-1] == pos_values

        # Unexpected keyword argument raises TypeError
        with pytest.raises(TypeError):
            dispatcher(**{**kw_values, "unexpected_kwarg": 1})

        # Wrong arity (missing required arg / too many positional args) raises TypeError
        with pytest.raises(TypeError):
            dispatcher()
        with pytest.raises(TypeError):
            dispatcher(*pos_values, "extra")
    finally:
        script_callbacks.remove_callbacks_for_function(handler)


@pytest.mark.parametrize(("dispatcher_name", "registrar_name", "is_collect"), _ZERO_ARG_DISPATCHERS)
def test_zero_arg_dispatcher_signatures_and_rejection(dispatcher_name, registrar_name, is_collect):
    from modules import script_callbacks

    dispatcher = getattr(script_callbacks, dispatcher_name)
    registrar = getattr(script_callbacks, registrar_name)

    sig = inspect.signature(dispatcher)
    assert tuple(sig.parameters) == ()

    called = []
    sentinel = object()

    if is_collect:
        def handler(res):
            called.append(True)
            res.append(sentinel)
    else:
        def handler():
            called.append(True)

    registrar(handler)
    try:
        result = dispatcher()
        assert called == [True]
        if is_collect:
            assert sentinel in result
        else:
            assert result is None

        with pytest.raises(TypeError):
            dispatcher("stray")
        with pytest.raises(TypeError):
            dispatcher(stray="arg")
    finally:
        script_callbacks.remove_callbacks_for_function(handler)

