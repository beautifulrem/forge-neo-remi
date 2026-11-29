from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import torch

sys.argv = sys.argv[:1]
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anima_block_compile import _FALLBACK_HANDLER_KEY, _FALLBACK_REASON_KEY, AnimaBlockCompileManager  # noqa: E402

SCRIPT = ROOT / "scripts" / "compile.py"
SPEC = importlib.util.spec_from_file_location("forge_compile_script_under_test", SCRIPT)
compile_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compile_script)


class _KModel:
    def __init__(self):
        self.diffusion_model = SimpleNamespace(blocks=torch.nn.ModuleList([torch.nn.Identity()]))

    def apply_model(self, value):
        return value


class _Process:
    def __init__(self, kmodel, anima=True, moss=False, krea2=False, qwen21=False):
        unet = SimpleNamespace(model=kmodel)
        self.sd_model = SimpleNamespace(
            is_anima_engine=anima,
            is_moss_engine=moss,
            is_krea2_engine=krea2,
            is_qwen21_engine=qwen21,
            forge_objects=SimpleNamespace(unet=unet),
        )
        self.extra_generation_params = {}


def _script():
    # __init__ only sets global dynamo options; keep them untouched for other tests.
    return compile_script.TorchCompileForForge.__new__(compile_script.TorchCompileForForge)


def _config(kmodel):
    return getattr(kmodel, compile_script._COMPILE_CONFIG_KEY, None)


def test_switching_from_per_block_to_whole_model_removes_the_block_compile():
    kmodel = _KModel()
    script = _script()
    script.process_batch(_Process(kmodel), "Anima per-block")
    assert AnimaBlockCompileManager.is_installed(kmodel)
    assert _config(kmodel) == "Anima per-block"

    script.process_batch(_Process(kmodel), "guard_filter_fn")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert getattr(kmodel.apply_model, compile_script._COMPILE_WRAPPER_KEY, False)
    assert _config(kmodel) == "guard_filter_fn"

    script.process_batch(_Process(kmodel), "Disable")
    assert kmodel.apply_model.__func__ is _KModel.apply_model
    assert _config(kmodel) is None


def test_per_block_is_ignored_on_non_anima_models():
    kmodel = _KModel()
    p = _Process(kmodel, anima=False)
    _script().process_batch(p, "Anima per-block")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert _config(kmodel) is None
    assert p.extra_generation_params["Torch compile"] == "Anima per-block ignored: non-Anima model"


def test_automatic_keeps_an_installed_block_compile_for_the_next_generation():
    kmodel = _KModel()
    script = _script()
    script.process_batch(_Process(kmodel), "Anima per-block")
    installed = kmodel.apply_model

    second = _Process(kmodel)
    script.process_batch(second, "Automatic")
    assert kmodel.apply_model is installed
    assert second.extra_generation_params == {}

    # A fallback reported later is recorded on the generation now running.
    getattr(kmodel, _FALLBACK_HANDLER_KEY)(RuntimeError("boom"))
    assert second.extra_generation_params["Torch compile"] == "Anima per-block fell back to eager: RuntimeError"

    # ... and one made earlier is recorded on every later generation.
    setattr(kmodel, _FALLBACK_REASON_KEY, "BackendCompilerFailed")
    third = _Process(kmodel)
    script.process_batch(third, "Automatic")
    assert kmodel.apply_model is installed
    assert third.extra_generation_params["Torch compile"] == "Anima per-block using eager fallback: BackendCompilerFailed"


def test_windows_precheck_follows_inductor_cxx_not_any_compiler_on_path(monkeypatch):
    on_path = set()
    monkeypatch.setattr(compile_script.sys, "platform", "win32")
    monkeypatch.setattr(compile_script.shutil, "which", lambda name: f"C:/bin/{name}.exe" if name in on_path else None)
    monkeypatch.delenv("CXX", raising=False)

    on_path.update({"g++", "clang-cl"})  # Inductor never runs these unless CXX says so
    assert not compile_script._windows_cpp_compiler_available()
    on_path.add("cl")
    assert compile_script._windows_cpp_compiler_available()

    monkeypatch.setenv("CXX", "clang-cl")
    on_path.clear()
    assert not compile_script._windows_cpp_compiler_available()
    on_path.add("clang-cl")
    assert compile_script._windows_cpp_compiler_available()


def test_per_block_without_windows_compiler_removes_compile_and_reports(monkeypatch):
    kmodel = _KModel()
    script = _script()
    script.process_batch(_Process(kmodel), "guard_filter_fn")
    assert _config(kmodel) == "guard_filter_fn"

    monkeypatch.setattr(compile_script.sys, "platform", "win32")
    monkeypatch.setattr(compile_script.shutil, "which", lambda name: None)
    p = _Process(kmodel)
    script.process_batch(p, "Anima per-block")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert kmodel.apply_model.__func__ is _KModel.apply_model
    assert _config(kmodel) is None
    assert "no C++ compiler found" in p.extra_generation_params["Torch compile"]


def test_moss_per_block_installs_only_on_moss_and_tracks_automatic_fallbacks():
    kmodel = SimpleNamespace(
        diffusion_model=SimpleNamespace(layers=torch.nn.ModuleList([torch.nn.Identity()])),
        apply_model=lambda value: value,
    )
    script = _script()

    p_non_moss = _Process(kmodel, anima=True, moss=False)
    script.process_batch(p_non_moss, "MOSS-Image per-block")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert p_non_moss.extra_generation_params["Torch compile"] == "MOSS-Image per-block ignored: non-MOSS-Image model"

    p_moss = _Process(kmodel, anima=False, moss=True)
    script.process_batch(p_moss, "MOSS-Image per-block")
    assert AnimaBlockCompileManager.is_installed(kmodel)
    assert _config(kmodel) == "MOSS-Image per-block"

    second = _Process(kmodel, anima=False, moss=True)
    script.process_batch(second, "Automatic")
    getattr(kmodel, _FALLBACK_HANDLER_KEY)(RuntimeError("boom"))
    assert second.extra_generation_params["Torch compile"] == "MOSS-Image per-block fell back to eager: RuntimeError"

    setattr(kmodel, _FALLBACK_REASON_KEY, "BackendCompilerFailed")
    third = _Process(kmodel, anima=False, moss=True)
    script.process_batch(third, "Automatic")
    assert third.extra_generation_params["Torch compile"] == "MOSS-Image per-block using eager fallback: BackendCompilerFailed"

    script.process_batch(_Process(kmodel, anima=False, moss=True), "Disable")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert _config(kmodel) is None


def test_krea2_per_block_installs_only_on_krea2_and_tracks_automatic_fallbacks():
    kmodel = SimpleNamespace(
        diffusion_model=SimpleNamespace(blocks=torch.nn.ModuleList([torch.nn.Identity()])),
        apply_model=lambda value: value,
    )
    script = _script()

    p_non_krea2 = _Process(kmodel, anima=True, krea2=False)
    script.process_batch(p_non_krea2, "Krea-2 per-block")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert p_non_krea2.extra_generation_params["Torch compile"] == "Krea-2 per-block ignored: non-Krea-2 model"

    p_krea2 = _Process(kmodel, anima=False, krea2=True)
    script.process_batch(p_krea2, "Krea-2 per-block")
    assert AnimaBlockCompileManager.is_installed(kmodel)
    assert _config(kmodel) == "Krea-2 per-block"

    second = _Process(kmodel, anima=False, krea2=True)
    script.process_batch(second, "Automatic")
    getattr(kmodel, _FALLBACK_HANDLER_KEY)(RuntimeError("boom"))
    assert second.extra_generation_params["Torch compile"] == "Krea-2 per-block fell back to eager: RuntimeError"

    setattr(kmodel, _FALLBACK_REASON_KEY, "BackendCompilerFailed")
    third = _Process(kmodel, anima=False, krea2=True)
    script.process_batch(third, "Automatic")
    assert third.extra_generation_params["Torch compile"] == "Krea-2 per-block using eager fallback: BackendCompilerFailed"

    script.process_batch(_Process(kmodel, anima=False, krea2=True), "Disable")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert _config(kmodel) is None


def test_qwen21_per_block_installs_only_on_qwen21_and_tracks_automatic_fallbacks():
    kmodel = SimpleNamespace(
        diffusion_model=SimpleNamespace(transformer_blocks=torch.nn.ModuleList([torch.nn.Identity()])),
        apply_model=lambda value: value,
    )
    script = _script()

    p_non_qwen21 = _Process(kmodel, anima=True, qwen21=False)
    script.process_batch(p_non_qwen21, "Qwen-2.1 per-block")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert p_non_qwen21.extra_generation_params["Torch compile"] == "Qwen-2.1 per-block ignored: non-Qwen-Image-2.1 model"

    p_qwen21 = _Process(kmodel, anima=False, qwen21=True)
    script.process_batch(p_qwen21, "Qwen-2.1 per-block")
    assert AnimaBlockCompileManager.is_installed(kmodel)
    assert _config(kmodel) == "Qwen-2.1 per-block"

    second = _Process(kmodel, anima=False, qwen21=True)
    script.process_batch(second, "Automatic")
    getattr(kmodel, _FALLBACK_HANDLER_KEY)(RuntimeError("boom"))
    assert second.extra_generation_params["Torch compile"] == "Qwen-2.1 per-block fell back to eager: RuntimeError"

    setattr(kmodel, _FALLBACK_REASON_KEY, "BackendCompilerFailed")
    third = _Process(kmodel, anima=False, qwen21=True)
    script.process_batch(third, "Automatic")
    assert third.extra_generation_params["Torch compile"] == "Qwen-2.1 per-block using eager fallback: BackendCompilerFailed"

    script.process_batch(_Process(kmodel, anima=False, qwen21=True), "Disable")
    assert not AnimaBlockCompileManager.is_installed(kmodel)
    assert _config(kmodel) is None


def _torch_compile_recorder(monkeypatch):
    calls = []
    real_compile = torch.compile

    def fake_compile(model, **kwargs):
        options = kwargs.get("options")
        # torch.compile's own argument rules (torch/__init__.py): mode and options exclude each other
        if kwargs.get("mode") is not None and options is not None:
            raise RuntimeError("Either mode or options can be specified, but both can't be specified at the same time.")
        calls.append({"model": model, **kwargs, "options": dict(options or {})})
        if options:
            options.pop("guard_filter_fn", None)  # what the real torch.compile does to the caller's dict
        return model

    monkeypatch.setattr(compile_script.torch, "compile", fake_compile)
    assert real_compile is not fake_compile
    return calls


def test_every_whole_model_preset_passes_torch_compile_argument_rules(monkeypatch):
    for preset in ("guard_filter_fn", "dynamic", "max-autotune", "max-autotune-no-cudagraphs", "reduce-overhead"):
        calls = _torch_compile_recorder(monkeypatch)
        kmodel = _KModel()
        _script().process_batch(_Process(kmodel, anima=False), preset)
        assert _config(kmodel) == preset
        assert kmodel.apply_model(3) == 3
        assert len(calls) == 1, preset
        assert "guard_filter_fn" in calls[0]["options"], preset
    assert calls[0]["options"]["triton.cudagraphs"] is True  # reduce-overhead's inductor options


def test_a_recompiled_model_keeps_the_guard_filter(monkeypatch):
    calls = _torch_compile_recorder(monkeypatch)
    kmodel = _KModel()
    _script().process_batch(_Process(kmodel, anima=False), "guard_filter_fn")
    kmodel.apply_model(1)
    delattr(kmodel, "_forge_compiled_model")  # what a model reload does
    kmodel.apply_model(1)
    assert len(calls) == 2
    assert all("guard_filter_fn" in call["options"] for call in calls)


def test_fresh_compile_config_gives_each_call_its_own_options():
    from anima_block_compile import block_compile_config, fresh_compile_config

    config = block_compile_config(lambda entries: [True for _ in entries])
    first, second = fresh_compile_config(config), fresh_compile_config(config)
    first["options"].pop("guard_filter_fn")
    assert "guard_filter_fn" in second["options"] and "guard_filter_fn" in config["options"]
    assert fresh_compile_config({"backend": "eager"}) == {"backend": "eager"}


def test_every_whole_model_preset_is_accepted_by_the_real_torch_compile(monkeypatch):
    real_compile = torch.compile
    for preset in ("guard_filter_fn", "dynamic", "max-autotune", "max-autotune-no-cudagraphs", "reduce-overhead"):
        calls = _torch_compile_recorder(monkeypatch)
        kmodel = _KModel()
        _script().process_batch(_Process(kmodel, anima=False), preset)
        kmodel.apply_model(0)
        config = {key: value for key, value in calls[0].items() if key != "model"}
        real_compile(torch.nn.Identity(), **config)  # lazy: argument checks only, nothing is compiled
