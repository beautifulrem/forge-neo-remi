"""Shared pytest bootstrap for every built-in extension test suite.

Keeps pytest's CLI arguments away from the WebUI's argv parser, isolates
``COMMANDLINE_ARGS`` / ``--ui-settings-file`` before ``modules.shared_cmd_options``
parses ``sys.argv`` (mirroring ``tests/conftest.py``), puts the repo and
``modules_forge/packages`` on ``sys.path``, registers the shared Remi test
harnesses in ``sys.modules``, adds only the extension roots that import
local helpers at collection time, and provides the ``ext_kit`` session fixture.
"""

from __future__ import annotations

import importlib.util
import os
import sys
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
    spec = importlib.util.spec_from_file_location("extension_script_harness", _REPO / "tests" / "extension_script_harness.py")
    assert spec is not None and spec.loader is not None
    module = sys.modules.get("extension_script_harness")
    if module is None or not hasattr(module, "load_harness"):
        module = importlib.util.module_from_spec(spec)
        sys.modules["extension_script_harness"] = module
        spec.loader.exec_module(module)
    return module


os.environ.pop("COMMANDLINE_ARGS", None)
_shared = _load_shared()
_shared.prepare_imports(ensure_settings_file=True)

# Parse sys.argv now, before any extension test file resets sys.argv = sys.argv[:1].
import modules.launch_utils  # noqa: E402
import modules.shared_cmd_options  # noqa: E402,F401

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
    resolved = file_path.resolve()
    if resolved.is_relative_to(_EXT_ROOT):
        parts = resolved.relative_to(_EXT_ROOT).parts
        if parts and parts[0] in _COLLECTION_SYS_PATH_EXTENSIONS:
            _shared.add_sys_path(_EXT_ROOT / parts[0])
    return None


@pytest.fixture(scope="session")
def ext_kit():
    return _shared.load_harness("remi_extension_kit")
