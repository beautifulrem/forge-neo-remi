"""Loads ``detail_daemon_testlib`` and ``schedule_cases`` before collection (it prepares
the WebUI imports), registered under their unique names for the test modules."""

import importlib.util
import sys
from pathlib import Path

for _name in ("detail_daemon_testlib", "schedule_cases"):
    if _name not in sys.modules:
        _spec = importlib.util.spec_from_file_location(_name, Path(__file__).with_name(f"{_name}.py"))
        assert _spec is not None and _spec.loader is not None
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_name] = _mod
        _spec.loader.exec_module(_mod)
