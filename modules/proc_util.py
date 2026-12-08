"""Shared bounded subprocess execution, process-tree termination, and non-interactive git helpers."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any


def git_environment(extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment for non-interactive git commands (never prompts for credentials or host keys)."""

    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    env["SSH_ASKPASS_REQUIRE"] = "never"
    if not env.get("GIT_SSH"):
        ssh = env.get("GIT_SSH_COMMAND") or "ssh"
        if "batchmode" not in ssh.lower():
            env["GIT_SSH_COMMAND"] = f"{ssh} -o BatchMode=yes"
    if extra_env:
        env.update(extra_env)
    return env


def installer_environment(script_path: str) -> dict[str, str]:
    """Non-interactive environment for an extension's ``install.py``."""

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{script_path}{os.pathsep}{env.get('PYTHONPATH', '')}"
    env["PIP_NO_INPUT"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def kill_tree(process: subprocess.Popen[Any], *, taskkill_timeout: float = 10) -> None:
    """Terminate ``process`` and any child processes holding its stdio pipes."""

    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, timeout=taskkill_timeout, check=False)
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    with contextlib.suppress(OSError):
        process.kill()


def run_bounded(
    argv: Sequence[str],
    *,
    cwd: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float,
    taskkill_timeout: float = 10,
) -> tuple[int, str, str]:
    """Run ``argv`` detached from any controlling terminal with a wall-clock timeout.

    Returns ``(returncode, stdout, stderr)``. Raises ``OSError`` if the process
    cannot start, or ``subprocess.TimeoutExpired`` after killing the process tree.
    """

    options: dict[str, Any] = {}
    if os.name == "nt":
        options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        options["start_new_session"] = True
    process = subprocess.Popen(
        list(argv),
        cwd=cwd,
        env=dict(env) if env is not None else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        **options,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(process, taskkill_timeout=taskkill_timeout)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError, ValueError):
            process.communicate(timeout=5)
        raise
    return process.returncode, stdout, stderr


def run_git(root: str | os.PathLike[str], *args: str, timeout: float = 5.0) -> str | None:
    """Run a non-interactive git command in ``root`` with UTF-8 decoding; return stripped stdout or ``None``."""

    git = os.environ.get("GIT", "git")
    try:
        rc, stdout, _stderr = run_bounded([git, "-C", os.fspath(root), *args], env=git_environment(), timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return stdout.strip() if rc == 0 else None
