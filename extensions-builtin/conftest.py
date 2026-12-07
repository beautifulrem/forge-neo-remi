"""Shared pytest bootstrap for every built-in extension test suite.

Keeps pytest's CLI arguments away from the WebUI's argv parser, isolates
``COMMANDLINE_ARGS`` / ``--ui-settings-file``, puts the repo and
``modules_forge/packages`` on ``sys.path``, registers the shared Remi test
harnesses in ``sys.modules``, adds only the extension roots that import
local helpers at collection time, and provides the ``ext_kit`` session fixture.
"""

from __future__ import annotations

import atexit
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_EXT_ROOT = Path(__file__).resolve().parent
_REPO = _EXT_ROOT.parent

# Only extensions whose test modules import extension-local packages at module
# collection time (before load_script() adds their root). Adding unrelated
# extensions like sd_forge_controlnet prematurely breaks ADetailer-Neo's
# optional-ControlNet import order before shared.opts is initialized.
_COLLECTION_SYS_PATH_EXTENSIONS = frozenset(
    {
        "anima-lora-layer-weight",
        "sd-forge-anima-prompt-rescale",
        "sd_forge_anima_guidance",
        "sd_forge_anima_hires_guard",
        "sd_forge_anima_presets",
    }
)


def _load_shared():
    module = sys.modules.get("extension_script_harness")
    if module is not None and hasattr(module, "load_harness"):
        return module
    spec = importlib.util.spec_from_file_location("extension_script_harness", _REPO / "tests" / "extension_script_harness.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["extension_script_harness"] = module
    spec.loader.exec_module(module)
    return module


def _keep_webui_argv(argv: list[str]) -> list[str]:
    kept: list[str] = []
    for flag in ("--ui-settings-file", "--lora-dir"):
        if flag in argv:
            idx = argv.index(flag)
            if idx + 1 < len(argv):
                kept.extend(argv[idx : idx + 2])
    if "--ui-settings-file" not in kept:
        settings_dir = tempfile.mkdtemp(prefix="remi-ext-tests-settings-")
        atexit.register(shutil.rmtree, settings_dir, True)
        kept.extend(["--ui-settings-file", os.path.join(settings_dir, "config.json")])
    return [argv[0], *kept] if argv else kept


os.environ.pop("COMMANDLINE_ARGS", None)
_preserved_argv = _keep_webui_argv(list(sys.argv))
_shared = _load_shared()
_shared.prepare_imports()
sys.argv = _preserved_argv

for _name in (
    "remi_port_harness",
    "remi_extension_kit",
    "remi_panel_harness",
    "remi_script_harness",
    "remi_anima_lora_harness",
):
    _shared.load_harness(_name)


def pytest_collect_file(file_path: Path, parent):
    del parent
    try:
        rel = file_path.resolve().relative_to(_EXT_ROOT)
    except ValueError:
        return None
    if rel.parts and rel.parts[0] in _COLLECTION_SYS_PATH_EXTENSIONS:
        _shared.add_sys_path(_EXT_ROOT / rel.parts[0])
    return None


@pytest.fixture(scope="session")
def ext_kit():
    return _shared.load_harness("remi_extension_kit")
