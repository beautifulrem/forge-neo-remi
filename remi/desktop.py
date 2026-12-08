"""Platform file-manager helpers (open a folder or reveal a file locally)."""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Any, cast


def _wsl_path(path: str) -> str:
    return subprocess.check_output(["wslpath", "-w", path], text=True, encoding="utf-8", errors="replace", timeout=5).strip()


def open_folder(path: str) -> None:
    """Open ``path`` in the file manager of the machine running the WebUI."""

    if not os.path.isdir(path):
        raise FileNotFoundError("the folder does not exist yet (it is created when an image is saved)")
    norm = os.path.normpath(path)
    system = platform.system()
    if system == "Windows":
        cast(Any, os).startfile(norm)
    elif system == "Darwin":
        # `open` launches a folder that is a bundle (Some.app): only reveal those
        subprocess.Popen(["open", "-R", norm] if os.path.splitext(norm.rstrip("/"))[1] else ["open", norm])
    elif "microsoft-standard-WSL2" in platform.uname().release:
        subprocess.Popen(["explorer.exe", _wsl_path(norm)])
    else:
        subprocess.Popen(["xdg-open", norm])


def reveal(path: str) -> None:
    """Show ``path`` in the file manager of the machine running the WebUI
    (selected where the platform can)."""

    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    system = platform.system()
    if system == "Windows":
        subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    elif system == "Darwin":
        subprocess.Popen(["open", "-R", path])
    elif "microsoft-standard-WSL2" in platform.uname().release:
        subprocess.Popen(["explorer.exe", "/select,", _wsl_path(path)])
    else:
        subprocess.Popen(["xdg-open", os.path.dirname(path)])
