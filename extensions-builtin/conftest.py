"""Shared pytest bootstrap for every built-in extension test suite.

Keeps pytest's CLI arguments away from the WebUI's argv parser, puts the repo
and ``modules_forge/packages`` on ``sys.path``, registers the shared Remi test
harnesses in ``sys.modules``, adds each collected extension's folder to
``sys.path``, and provides the ``ext_kit`` session fixture.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_EXT_ROOT = Path(__file__).resolve().parent
_REPO = _EXT_ROOT.parent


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


_shared = _load_shared()
_shared.prepare_imports()

for _name in (
    "remi_port_harness",
    "remi_extension_kit",
    "remi_panel_harness",
    "remi_script_harness",
    "remi_anima_lora_harness",
):
    _shared.load_harness(_name)


def pytest_collect_file(file_path: Path, parent):  # noqa: ARG001
    try:
        rel = file_path.resolve().relative_to(_EXT_ROOT)
    except ValueError:
        return None
    if rel.parts:
        _shared.prepare_imports(_EXT_ROOT / rel.parts[0])
    return None


@pytest.fixture(scope="session")
def ext_kit():
    return _shared.load_harness("remi_extension_kit")
