"""Shared fakes for the built-in Anima panels' script tests.

Not a test module. The extension suites load it by file path: each runs from
its own extension folder, where the repo ``tests`` directory is not an
importable package (and putting it on sys.path would shadow the real
``backend`` package with ``tests/backend``).

:func:`load_script` imports an extension script as the WebUI does,
:func:`make_process` fakes a pass on an Anima model, and :func:`forge_source`
runs selected definitions of a WebUI module that needs the full install to
import.
"""

from __future__ import annotations

import ast
import atexit
import functools
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
_LEGACY_SCRIPT_HOOKS = {"ui", "on_before_component", "on_after_component", "before_component", "after_component"}
sys.modules.setdefault("extension_script_harness", sys.modules[__name__])


_PRESERVED_WEBUI_FLAGS = ("--ui-settings-file", "--lora-dir")


def _keep_webui_argv(argv: list[str], *, ensure_settings_file: bool = False) -> list[str]:
    """Strip pytest CLI args while preserving isolated ``--ui-settings-file`` / ``--lora-dir``."""

    kept: list[str] = []
    has_settings = False
    i = 1
    while i < len(argv):
        arg = argv[i]
        matched = False
        for flag in _PRESERVED_WEBUI_FLAGS:
            if arg == flag and i + 1 < len(argv):
                kept.extend([arg, argv[i + 1]])
                has_settings = has_settings or flag == "--ui-settings-file"
                i += 2
                matched = True
                break
            if arg.startswith(f"{flag}="):
                kept.append(arg)
                has_settings = has_settings or flag == "--ui-settings-file"
                i += 1
                matched = True
                break
        if not matched:
            i += 1
    if ensure_settings_file and not has_settings:
        settings_dir = tempfile.mkdtemp(prefix="remi-ext-tests-settings-")
        atexit.register(shutil.rmtree, settings_dir, True)
        kept.extend(["--ui-settings-file", os.path.join(settings_dir, "config.json")])
    return [argv[0], *kept] if argv else kept


def add_sys_path(path: Path | str | None) -> None:
    """Insert ``path`` at the front of ``sys.path`` if not already present (without touching ``sys.argv``)."""

    if path is not None and str(path) not in sys.path:
        sys.path.insert(0, str(path))


def prepare_imports(extension_root: Path | str | None = None, *, ensure_settings_file: bool = False) -> None:
    """Make the WebUI modules importable outside the WebUI (idempotent): the
    WebUI modules parse ``sys.argv`` on first import, so pytest's own
    arguments are dropped while preserving any isolated settings/lora flags."""

    sys.argv = _keep_webui_argv(list(sys.argv), ensure_settings_file=ensure_settings_file)
    for path in (REPO / "modules_forge" / "packages", REPO, extension_root):
        add_sys_path(path)


prepare_webui_imports = prepare_imports


def load_harness(name: str):
    """Load ``tests/<name>.py`` once and register it under ``name`` in ``sys.modules``."""

    module = sys.modules.get(name)
    if module is not None and getattr(module, "__file__", None):
        return module
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_script(path: Path | str, name: str):
    """Import one extension script the way Forge does, without the full WebUI."""

    path = Path(path).resolve()
    prepare_imports(path.parents[1])
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def script_layout(script, tab: str = "txt2img", *, owner: str | None = None, check_show: bool = False):
    """``script``'s ``ScriptLayout`` on ``tab``, built as ``ScriptRunner.build_layouts`` does."""

    from modules.scripts import script_slug
    from remi.ui import ScriptLayout

    is_img2img = tab == "img2img"
    script.tabname = tab
    script.is_img2img = is_img2img
    script.is_txt2img = not is_img2img
    if check_show and not script.show(is_img2img):
        return None
    return ScriptLayout(script.params(is_img2img), owner=owner or script_slug(script.title()), order=script.param_order)


def schema_json(layout, *, ensure_ascii: bool = True) -> dict:
    """The exported layout tree, round-tripped through strict JSON."""

    from remi.ui import to_schema

    return json.loads(json.dumps(to_schema(layout.root), allow_nan=False, ensure_ascii=ensure_ascii))


def load_json(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def assert_no_gradio_script_hooks(path: Path | str) -> None:
    """No class in ``path`` keeps an A1111 UI hook (``ui()``, component
    callbacks): its arguments come from ``params()``."""

    path = Path(path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    left = [f"{cls.name}.{item.name}" for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef) for item in cls.body if isinstance(item, ast.FunctionDef) and item.name in _LEGACY_SCRIPT_HOOKS]
    assert left == [], f"{path}: {left}"


class Patcher:
    """The slice of a Forge UNet patcher the block patches touch."""

    def __init__(self, blocks, options=None):
        dit = SimpleNamespace(blocks=torch.nn.ModuleList([torch.nn.Identity() for _ in range(blocks)]), patch_temporal=1)
        self.model = SimpleNamespace(diffusion_model=dit)
        self.model_options = dict(options or {})

    def clone(self):
        clone = Patcher(0, self.model_options)
        clone.model = self.model
        return clone

    def set_model_unet_function_wrapper(self, wrapper):
        self.model_options["model_function_wrapper"] = wrapper


def make_process(blocks=28):
    """A processing object on an Anima model, and its UNet patcher."""

    unet = Patcher(blocks)
    sd_model = SimpleNamespace(is_anima_engine=True, forge_objects=SimpleNamespace(unet=unet))
    return SimpleNamespace(sd_model=sd_model, extra_generation_params={}), unet


def forge_source(path, names, namespace=None) -> dict:
    """``namespace`` with the top-level functions, classes and assignments
    ``names`` of the WebUI module at ``path`` (relative to the repo) run in
    it: for code whose module needs the full WebUI install to import."""

    path = REPO / path
    namespace = {} if namespace is None else namespace
    tree = ast.parse(path.read_text(encoding="utf8"))
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
        or (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names)
    ]
    exec(compile(ast.Module(nodes, []), str(path), "exec"), namespace)  # noqa: S102 - our own source file
    assert set(names) <= set(namespace), set(names) - set(namespace)
    return namespace


@functools.cache
def _infotext_code() -> dict:
    return forge_source("modules/infotext_utils.py", {"re_param_code", "quote", "unquote"}, {"json": json, "re": re})


def through_infotext(params: Mapping) -> dict:
    """``params`` written into a parameters line as processing writes it and
    read back as ``parse_generation_parameters`` reads the pairs."""

    code = _infotext_code()
    line = "Steps: 20, Sampler: Euler, " + ", ".join(f"{key}: {code['quote'](value)}" for key, value in params.items() if value is not None)
    return {key: code["unquote"](value) for key, value in re.findall(code["re_param_code"], line)}
