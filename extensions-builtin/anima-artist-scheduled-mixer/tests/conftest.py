"""Before any test file is collected: pytest's arguments kept away from the
WebUI's argv parser and the WebUI modules importable (see
``prepare_imports`` of the repo's tests/remi_anima_lora_harness.py), so
every file runs the same alone, in the suite, and in any order. The
extension folder goes on sys.path, as Forge has it (modules/scripts.py), so
``lib_artist_mixer`` imports from wherever pytest is started."""

import importlib.util
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("remi_anima_lora_harness", Path(__file__).resolve().parents[3] / "tests" / "remi_anima_lora_harness.py")
_harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_harness)
_harness.prepare_imports(Path(__file__).resolve().parents[1])

if "artist_mixer_testlib" not in sys.modules:
    _lib_spec = importlib.util.spec_from_file_location("artist_mixer_testlib", Path(__file__).with_name("artist_mixer_testlib.py"))
    assert _lib_spec is not None and _lib_spec.loader is not None
    _lib_mod = importlib.util.module_from_spec(_lib_spec)
    sys.modules["artist_mixer_testlib"] = _lib_mod
    _lib_spec.loader.exec_module(_lib_mod)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    """Each test has its own data folder: the templates the panel's
    defaults and template controls read."""
    from modules import paths_internal

    monkeypatch.setattr(paths_internal, "data_path", str(tmp_path))
    return tmp_path
