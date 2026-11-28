"""pytest's arguments kept away from the WebUI's argv parser.

``networks`` scans the LoRA folder when imported: an empty one keeps the
tests from reading (and hashing) the LoRAs of the checkout they run in."""

import atexit
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]
for _path in (_REPO / "modules_forge" / "packages", _REPO):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_LORA_DIR = tempfile.mkdtemp(prefix="remi-lora-test-")
atexit.register(shutil.rmtree, _LORA_DIR, True)

_kept: list[str] = []
if "--ui-settings-file" in sys.argv:
    _idx = sys.argv.index("--ui-settings-file")
    if _idx + 1 < len(sys.argv):
        _kept = sys.argv[_idx : _idx + 2]

if "modules.shared_cmd_options" in sys.modules:
    _cmd_opts = sys.modules["modules.shared_cmd_options"].cmd_opts
    _cmd_opts.lora_dir = _LORA_DIR
    _cmd_opts.lora_dirs = []
else:
    sys.argv = [*sys.argv[:1], *_kept, "--lora-dir", _LORA_DIR]


@pytest.fixture(scope="module", autouse=True)
def _isolated_lora_dir():
    from modules import shared

    old_dir = shared.cmd_opts.lora_dir
    old_dirs = shared.cmd_opts.lora_dirs
    shared.cmd_opts.lora_dir = _LORA_DIR
    shared.cmd_opts.lora_dirs = []
    try:
        yield
    finally:
        shared.cmd_opts.lora_dir = old_dir
        shared.cmd_opts.lora_dirs = old_dirs
