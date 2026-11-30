"""``modules.images`` imports in a fresh process.

It imports ``sd_samplers``, whose chain reaches ``modules.upscaler``; upscaler took ``LANCZOS`` / ``NEAREST``
from the half-initialised ``modules.images`` and raised "cannot import name 'LANCZOS' from partially
initialized module". The webui imports other modules first, so only a process that starts with
``modules.images`` (a pytest-xdist worker running ``remi.files.FileStore.scan_outputs`` first; a tool)
saw it.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _fresh(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "REMI_TEST_PATHS": os.pathsep.join([str(ROOT), str(ROOT / "modules_forge" / "packages")]), "REMI_TEST_TMP": str(tmp_path)}
    env.pop("PYTHONPATH", None)
    # no extra argv: the webui parses the command line
    return subprocess.run([sys.executable, "-P", "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)


PRELUDE = "import os, sys; sys.path[:0] = os.environ['REMI_TEST_PATHS'].split(os.pathsep); tmp = os.environ['REMI_TEST_TMP']\n"


def test_modules_images_imports_first(tmp_path):
    done = _fresh(PRELUDE + "import modules.images as images; print(images.LANCZOS, images.NEAREST)", tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]

    done = _fresh(PRELUDE + "import modules.upscaler as upscaler; print(upscaler.LANCZOS)", tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]


def test_scan_outputs_runs_first_in_a_process(tmp_path):
    code = PRELUDE + (
        "import os\n"
        "from remi.files import FileStore\n"
        "os.makedirs(os.path.join(tmp, 'outputs'))\n"
        "store = FileStore(os.path.join(tmp, 'data'))\n"
        "try:\n"
        "    print(store.scan_outputs([os.path.join(tmp, 'outputs')]))\n"
        "finally:\n"
        "    store.close()\n"
    )
    done = _fresh(code, tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip().splitlines()[-1] == "0"
