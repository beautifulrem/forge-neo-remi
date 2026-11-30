"""
This script installs necessary requirements and launches main program in webui.py
"""

import contextlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Final, NamedTuple

from modules import cmd_args, errors
from modules.paths_internal import extensions_builtin_dir, extensions_dir, script_path
from modules.timer import startup_timer
from modules_forge import forge_version
from modules_forge.config import always_disabled_extensions


def _is_help_flag(arg: str) -> bool:
    # argparse also accepts unambiguous prefixes of long options (--he, --hel)
    return arg == "-h" or (arg.startswith("--he") and "--help".startswith(arg))


_help_requested = any(_is_help_flag(a) for a in sys.argv[1:])

# --help is answered at the end of this module, once the extension preloads have
# registered their flags; parsing it here would print only the core options
args, _ = cmd_args.parser.parse_known_args([a for a in sys.argv[1:] if not _is_help_flag(a)])

python = sys.executable
git = os.environ.get("GIT", "git")
index_url = os.environ.get("INDEX_URL", "")
dir_repos = "repositories"

default_command_live = os.environ.get("WEBUI_LAUNCH_LIVE_OUTPUT") == "1"


def check_python_version():
    major = sys.version_info.major
    minor = sys.version_info.minor
    micro = sys.version_info.micro

    if minor < 13:
        import modules.errors

        modules.errors.print_error_explanation(f"""
            This program is tested with 3.13.15 Python, but you have {major}.{minor}.{micro}.
            If you encounter any error regarding unsuccessful package/library installation,
            please upgrade to the latest version of 3.13 Python,
            and delete the current Python "venv" folder in WebUI's directory.

            Use --skip-python-version-check to suppress this warning
            """)


def git_tag():
    # Remi's release first (remi/release.py: stdlib only, so it runs before the requirements are installed)
    from remi.release import current

    return f"Remi {current().describe()} - Forge {forge_version.version} {forge_version.release}"


def run(command, desc=None, errdesc=None, custom_env=None, live: bool = default_command_live) -> str:
    if desc is not None:
        print(desc)

    run_kwargs = {
        "args": command,
        "shell": True,
        "env": os.environ if custom_env is None else custom_env,
        "encoding": "utf8",
        "errors": "ignore",
    }

    if not live:
        run_kwargs["stdout"] = run_kwargs["stderr"] = subprocess.PIPE

    result = subprocess.run(**run_kwargs)

    if result.returncode != 0:
        error_bits = [
            f"{errdesc or 'Error running command'}.",
            f"Command: {command}",
            f"Error code: {result.returncode}",
        ]
        if result.stdout:
            error_bits.append(f"stdout: {result.stdout}")
        if result.stderr:
            error_bits.append(f"stderr: {result.stderr}")
        raise RuntimeError("\n".join(error_bits))

    return result.stdout or ""


def _torch_version() -> tuple[str, str]:
    """Given `2.10.0.dev20251111+cu130` ; Return `("2.10.0", "cu130")`"""
    import importlib.metadata

    ver = importlib.metadata.version("torch")
    m = re.fullmatch(r"(\d+\.\d+\.\d+)(?:[^+]+)?(?:\+(.+))?", ver)

    if m is None:
        print("\n\nFailed to parse PyTorch version...")
        ver = os.environ.get("PYTORCH_VERSION", "2.10.0+cu130")
        print("Assuming: ", ver)
        print('(you can change this with `export PYTORCH_VERSION="..."`)\n\n')
        m = re.search(r"(\d+\.\d+\.\d+)(?:[^+]+)?\+(.+)", ver)

    if m is None:
        raise ValueError(f"Invalid PyTorch version: {ver}")
    return m.group(1), m.group(2) or "cpu"


def is_installed(package):
    try:
        dist = importlib.metadata.distribution(package)
    except importlib.metadata.PackageNotFoundError:
        try:
            spec = importlib.util.find_spec(package)
        except ModuleNotFoundError:
            return False

        return spec is not None

    return dist is not None


def repo_dir(name):
    return os.path.join(script_path, dir_repos, name)


def run_pip(command, desc=None, live=default_command_live, custom_env=None):
    if args.skip_install:
        return

    index_url_line = f" --index-url {index_url}" if index_url != "" else ""
    return run(f'"{python}" -m pip {command} --prefer-binary{index_url_line}', desc=f"Installing {desc}", errdesc=f"Couldn't install {desc}", custom_env=custom_env, live=live)


def sparge_install_plan(nt: bool, ver_CUDA: str, environ, which=shutil.which) -> tuple[str | None, dict | None, str | None]:
    """How ``--sparge`` installs ``spas_sage_attn`` (SpargeAttn, the kernel of the RadialAttention
    extension): ``(pip arguments, environment, problem)``; with a problem, nothing is installed.

    Both come from woct0rdho's fork at one commit (``abi3_stable``: libtorch stable ABI, any torch
    from 2.9). Windows gets its published wheel (built for CUDA 13.0 and 12.8). There is no wheel
    for Linux, so pip builds that commit against the installed torch (``--no-build-isolation``),
    which needs the CUDA toolkit (``nvcc``). nvcc gets ``--pre-include cassert``: CUDA 13's
    ``cuda_fp8.hpp`` calls ``assert`` without including ``<cassert>``, and the upstream repo's fix
    for that, ``-Xcompiler -include,cassert``, also reaches nvcc's host compile of the already
    preprocessed source, where ``c++config.h`` comes in a second time ("redefinition of
    'void std::__terminate()'" with any GCC and CUDA 12 or 13). ``SPARGE_PACKAGE`` replaces the
    package (a wheel path or URL)."""

    commit = "1af24c88998b963e2a3280254f53fa0f91e98e5d"
    if nt:
        cuda = "cu130" if ver_CUDA.startswith("cu13") else "cu128"
        wheel = f"https://github.com/woct0rdho/SpargeAttn/releases/download/v0.1.0-windows.post4/spas_sage_attn-0.1.0+{cuda}torch2.9.0andhigher.post4-cp39-abi3-win_amd64.whl"
        return f"install -U --no-deps {environ.get('SPARGE_PACKAGE', wheel)}", None, None

    if "SPARGE_PACKAGE" in environ:
        return f'install -U --no-deps "{environ["SPARGE_PACKAGE"]}"', None, None
    if not ver_CUDA.startswith("cu"):
        return None, None, f"SpargeAttn needs an NVIDIA GPU and a CUDA build of PyTorch (this one is {ver_CUDA})"
    cuda_home = environ.get("CUDA_HOME") or environ.get("CUDA_PATH")
    if not (which("nvcc") or (cuda_home and os.path.isfile(os.path.join(cuda_home, "bin", "nvcc")))):
        return None, None, "SpargeAttn has no Linux wheel: building it needs the CUDA toolkit (nvcc on PATH, or CUDA_HOME); or set SPARGE_PACKAGE to a wheel"

    env = dict(environ)
    flags = env.get("NVCC_APPEND_FLAGS", "")
    if "cassert" not in flags:
        env["NVCC_APPEND_FLAGS"] = f"{flags} --pre-include cassert".strip()
    if not env.get("CXX") and which("g++"):
        # a standalone Python (uv, python-build-standalone) names clang++ as its C++ compiler
        env["CXX"] = "g++"
        if not env.get("CC") and which("gcc"):
            env["CC"] = "gcc"
    return f'install --no-build-isolation --no-deps "spas_sage_attn@git+https://github.com/woct0rdho/SpargeAttn@{commit}"', env, None


def install_sparge(ver_CUDA: str, triton_package: str) -> bool:
    """``--sparge``: install SpargeAttn as ``sparge_install_plan`` says; False when it did not."""
    command, env, problem = sparge_install_plan(os.name == "nt", ver_CUDA, os.environ)
    if problem:
        print(f"Not installing SpargeAttn: {problem}")
        return False
    try:
        if os.name == "nt" and not is_installed("triton"):
            run_pip(f"install -U -I --no-deps {triton_package}", "triton")
        if env is not None and not (is_installed("setuptools") and is_installed("wheel")):
            run_pip("install setuptools wheel", "setuptools")
        run_pip(command, "SpargeAttn (spas_sage_attn)" + (", building it from source: this takes a while" if env is not None else ""), custom_env=env)
    except RuntimeError as e:
        print(f"Failed to install SpargeAttn; Please manually install it\n{e}")
        return False
    startup_timer.record("install spas_sage_attn")
    return True

def check_run_python(code: str, *, return_error: bool = False) -> bool | tuple[bool, str]:
    result = subprocess.run([python, "-c", code], capture_output=True, shell=False)
    if return_error:
        return result.returncode == 0, result.stderr
    else:
        return result.returncode == 0


def git_fix_workspace(*args, **kwargs):
    raise NotImplementedError()


def run_git(*args, **kwargs):
    raise NotImplementedError()


def git_clone(*args, **kwargs):
    raise NotImplementedError()


def _kill_installer_tree(proc: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5, check=False)
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()


def git_pull_recursive(dir):
    pull_timeout = float(os.environ.get("REMI_GIT_PULL_TIMEOUT", "120"))
    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    for subdir, _, _ in os.walk(dir):
        if os.path.exists(os.path.join(subdir, ".git")):
            try:
                output = subprocess.check_output(
                    [git, "-C", subdir, "pull", "--autostash"],
                    env=git_env,
                    stdin=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                    timeout=pull_timeout,
                )
                print(f"Pulled changes for repository in '{subdir}':\n{output.decode('utf-8', errors='replace').strip()}\n")
            except subprocess.CalledProcessError as e:
                out = e.output.decode("utf-8", errors="replace").strip() if e.output else str(e)
                print(f"Couldn't perform 'git pull' on repository in '{subdir}':\n{out}\n")
            except subprocess.TimeoutExpired:
                print(f"Timed out after {pull_timeout:.0f}s performing 'git pull' on repository in '{subdir}'\n")


def run_extension_installer(extension_dir, *, timeout: float | None = None) -> bool:
    path_installer = os.path.join(extension_dir, "install.py")
    if not os.path.isfile(path_installer):
        return True

    effective_timeout = float(os.environ.get("REMI_INSTALLER_TIMEOUT", "300")) if timeout is None else float(timeout)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{script_path}{os.pathsep}{env.get('PYTHONPATH', '')}"
    env["PIP_NO_INPUT"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"

    popen_kwargs: dict[str, Any] = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(
            [python, path_installer],
            cwd=script_path,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **popen_kwargs,
        )
    except Exception as e:
        errors.report(f"Error starting install.py for extension {extension_dir}: {e}")
        return False

    try:
        stdout, stderr = proc.communicate(timeout=effective_timeout)
    except subprocess.TimeoutExpired:
        _kill_installer_tree(proc)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError, ValueError):
            proc.communicate(timeout=5)
        errors.report(f"Timed out after {effective_timeout:.0f}s running install.py for extension {extension_dir}")
        return False

    if proc.returncode != 0:
        detail = (stderr or stdout or "").strip()
        msg = f"Error running install.py for extension {extension_dir} (exit code {proc.returncode})"
        if detail:
            msg = f"{msg}:\n{detail}"
        errors.report(msg)
        return False

    if stdout and stdout.strip():
        print(stdout.strip())
    return True


def list_extensions(settings_file):
    settings = {}

    try:
        with open(settings_file, "r", encoding="utf8") as file:
            settings = json.load(file)
    except FileNotFoundError:
        pass
    except Exception:
        errors.report(f'\nCould not load settings\nThe config file "{settings_file}" is likely corrupted\nIt has been moved to the "tmp/config.json"\nReverting config to default\n\n' "", exc_info=True)
        os.replace(settings_file, os.path.join(script_path, "tmp", "config.json"))

    disabled_extensions = set(settings.get("disabled_extensions", []) + always_disabled_extensions)
    disable_all_extensions = settings.get("disable_all_extensions", "none")

    if disable_all_extensions != "none" or args.disable_extra_extensions or args.disable_all_extensions or not os.path.isdir(extensions_dir):
        return []

    return [x for x in os.listdir(extensions_dir) if x not in disabled_extensions]


def list_extensions_builtin(settings_file):
    settings = {}

    try:
        with open(settings_file, "r", encoding="utf8") as file:
            settings = json.load(file)
    except FileNotFoundError:
        pass
    except Exception:
        errors.report(f'\nCould not load settings\nThe config file "{settings_file}" is likely corrupted\nIt has been moved to the "tmp/config.json"\nReverting config to default\n\n' "", exc_info=True)
        os.replace(settings_file, os.path.join(script_path, "tmp", "config.json"))

    disabled_extensions = set(settings.get("disabled_extensions", []))
    disable_all_extensions = settings.get("disable_all_extensions", "none")

    if disable_all_extensions != "none" or args.disable_extra_extensions or args.disable_all_extensions or not os.path.isdir(extensions_builtin_dir):
        return []

    return [x for x in os.listdir(extensions_builtin_dir) if x not in disabled_extensions]


def run_extensions_installers(settings_file):
    if not os.path.isdir(extensions_dir):
        return

    with startup_timer.subcategory("run extensions installers"):
        for dirname_extension in list_extensions(settings_file):
            logging.debug(f"Installing {dirname_extension}")

            path = os.path.join(extensions_dir, dirname_extension)

            if os.path.isdir(path):
                run_extension_installer(path)
                startup_timer.record(dirname_extension)

    if not os.path.isdir(extensions_builtin_dir):
        return

    with startup_timer.subcategory("run extensions_builtin installers"):
        for dirname_extension in list_extensions_builtin(settings_file):
            logging.debug(f"Installing {dirname_extension}")

            path = os.path.join(extensions_builtin_dir, dirname_extension)

            if os.path.isdir(path):
                run_extension_installer(path)
                startup_timer.record(dirname_extension)


re_requirement = re.compile(r"\s*(\S+)\s*==\s*([^\s;]+)\s*")


def requirements_met(requirements_file):
    """
    Does a simple parse of a requirements.txt file to determine
    whether all dependencies are already installed.
    """

    import importlib.metadata

    import packaging.version

    with open(requirements_file, "r", encoding="utf8") as file:
        for line in file:
            if line.strip() == "":
                continue

            if (m := re.match(re_requirement, line)) is None:
                continue

            package = m.group(1)
            version_required = m.group(2)

            try:
                version_installed = importlib.metadata.version(package)
            except Exception:
                return False

            if version_installed is None:
                return False

            if packaging.version.parse(version_installed) < packaging.version.parse(version_required):
                return False

    return True


# CUDA 13.0 wheels need an NVIDIA driver >= 580; torch 2.14.0 / torchvision 0.29.0 / xformers 0.0.35
# also exist as CUDA 12.6 wheels (driver >= 525) for Windows and Linux.
CUDA_FLAVOR_MIN_DRIVER = (("cu130", 580), ("cu126", 525))


# The Nunchaku wheels prepare_environment() points at (tonera/vitoom-nunchaku): 1.4.0 is built for
# CUDA 13.0 + PyTorch 2.14 only (CPython 3.11-3.13, Linux x86_64 and Windows), not for the cu126
# PyTorch the launcher picks below driver 580
NUNCHAKU_WHEEL_BUILDS = (("cu130", "2.14"),)
NUNCHAKU_WHEEL_PYTHONS = ("cp311", "cp312", "cp313")


def nunchaku_wheel_problem(cuda_tag: str, torch_minor: str, python_tag: str, driver_major: int | None = None) -> str | None:
    """Why no published Nunchaku wheel fits this PyTorch / Python, or None when one does.

    ``cuda_tag`` is torch's local version ("cu130", "cu126", "cpu", "rocm7.0"), ``torch_minor``
    "2.14", ``python_tag`` "cp313", ``driver_major`` the NVIDIA driver (None: unknown).
    No CUDA 12 build of Nunchaku exists for PyTorch 2.14 (nunchaku-ai's releases stop at 2.12,
    tonera's are cu13.0 only), and a cu13.0 wheel under cu126 PyTorch fails to import
    (``libcudart.so.13: cannot open shared object file``): the fix is the CUDA 13.0 PyTorch."""
    if not re.fullmatch(r"cu\d{3}", cuda_tag):
        return f"Nunchaku (SVDQuant) needs a CUDA build of PyTorch; this one is {torch_minor}+{cuda_tag}"
    if (cuda_tag, torch_minor) in NUNCHAKU_WHEEL_BUILDS and python_tag in NUNCHAKU_WHEEL_PYTHONS:
        return None
    published = " or ".join(f"CUDA {c[2:-1]}.{c[-1]} + PyTorch {t}" for c, t in NUNCHAKU_WHEEL_BUILDS)
    if not any(cuda_tag == c for c, _ in NUNCHAKU_WHEEL_BUILDS):
        cu130_driver = dict(CUDA_FLAVOR_MIN_DRIVER)["cu130"]
        if driver_major is not None and driver_major >= cu130_driver:
            remedy = f"this NVIDIA driver ({driver_major}) runs the CUDA 13.0 PyTorch: relaunch with --reinstall-torch --nunchaku (and without a TORCH_COMMAND that pins {cuda_tag})"
        else:
            current = "" if driver_major is None else f" (this one is {driver_major})"
            remedy = f"update the NVIDIA driver to {cu130_driver} or newer{current}, then relaunch with --reinstall-torch --nunchaku (the launcher then installs the CUDA 13.0 PyTorch)"
    elif not any(torch_minor == t for _, t in NUNCHAKU_WHEEL_BUILDS):
        remedy = "relaunch with --reinstall-torch --nunchaku to install the launcher's PyTorch"
    else:
        remedy = f"use CPython {', '.join(NUNCHAKU_WHEEL_PYTHONS)}"
    return f"no Nunchaku wheel is published for CUDA {cuda_tag[2:-1]}.{cuda_tag[-1]} + PyTorch {torch_minor} on {python_tag} (only {published}); {remedy}, or set NUNCHAKU_PACKAGE to a wheel built for this PyTorch"


def nvidia_driver_major() -> int | None:
    """The NVIDIA driver's major version (nvidia-smi), or None without one."""
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"\s*(\d+)\.", result.stdout or "")
    return int(m.group(1)) if result.returncode == 0 and m else None


def default_cuda_flavor(driver_major: int | None) -> str:
    """cu130 unless the installed driver is known to be too old for it."""
    if driver_major is None:
        return "cu130"
    for flavor, min_driver in CUDA_FLAVOR_MIN_DRIVER:
        if driver_major >= min_driver:
            return flavor
    return "cu126"  # older still: the install works, the GPU check below names the driver


def default_torch_index_url(*, platform: str = None, driver_major: int | None = None) -> str:
    if "TORCH_INDEX_URL" in os.environ:
        return os.environ["TORCH_INDEX_URL"]
    platform = sys.platform if platform is None else platform
    if driver_major is None and platform != "darwin":
        driver_major = nvidia_driver_major()
    return f"https://download.pytorch.org/whl/{default_cuda_flavor(driver_major)}"


def default_torch_command(*, platform: str = None, driver_major: int | None = None) -> str:
    """Select native macOS wheels, or the CUDA build the NVIDIA driver supports on other platforms."""
    platform = sys.platform if platform is None else platform
    if platform == "darwin":
        return "pip install torch torchvision"

    if "TORCH_INDEX_URL" in os.environ:  # the owner's index: keep the reference CUDA pair
        return f"pip install torch==2.14.0+cu130 torchvision==0.29.0+cu130 --extra-index-url {os.environ['TORCH_INDEX_URL']}"
    flavor = default_cuda_flavor(nvidia_driver_major() if driver_major is None else driver_major)
    torch_index_url = f"https://download.pytorch.org/whl/{flavor}"
    return f"pip install torch==2.14.0+{flavor} torchvision==0.29.0+{flavor} --extra-index-url {torch_index_url}"


def clear_restart_marker() -> None:
    """Consume tmp/restart (webui.sh / webui.bat relaunch while it exists).

    Called by prepare_environment() and, with --skip-prepare-environment, by launch.py:
    otherwise one restart from the UI leaves the marker behind and every later exit relaunches."""
    try:
        # the existence of this file is a signal that webui needs to be restarted when it stops execution
        os.remove(os.path.join(script_path, "tmp", "restart"))
        os.environ.setdefault("SD_WEBUI_RESTARTING", "1")
    except OSError:
        pass


def prepare_environment():
    driver_major = None if sys.platform == "darwin" else nvidia_driver_major()
    torch_index_url = default_torch_index_url(driver_major=driver_major)
    torch_command = os.environ.get("TORCH_COMMAND", default_torch_command(driver_major=driver_major))
    xformers_package = os.environ.get("XFORMERS_PACKAGE", f"xformers==0.0.35 --extra-index-url {torch_index_url}")
    pynvml_package = os.environ.get("PYNVML_PACKAGE", "nvidia-ml-py==13.615.71")

    packaging_package = os.environ.get("PACKAGING_PACKAGE", "packaging==26.3")
    requirements_file = os.environ.get("REQS_FILE", "requirements.txt")

    clear_restart_marker()

    if not args.skip_python_version_check:
        check_python_version()

    startup_timer.record("checks")

    tag = git_tag()

    print(f"Python {sys.version}")
    print(f"Version: {tag}")

    if args.reinstall_torch or not is_installed("torch") or not is_installed("torchvision"):
        run(f'"{python}" -m {torch_command}', "Installing PyTorch", "Couldn't install PyTorch", live=True)
        startup_timer.record("install torch")

    if not args.skip_torch_cuda_test:
        TORCH_CHECK: str = """
import torch
device = torch.accelerator.current_accelerator(check_available=True)
assert device is not None
torch.ones([1], device=device).mul_(2.0).cpu()
        """

        success, err = check_run_python(TORCH_CHECK, return_error=True)
        if not success:
            if "older driver" in str(err).lower():
                raise SystemError("Please update your GPU driver or manually install older version of PyTorch")
            if "no kernel image" in str(err).lower():
                raise SystemError("Please manually install older version of PyTorch")
            raise RuntimeError("PyTorch is not able to access any compute device (GPU)")
        startup_timer.record("torch GPU test")

    if not is_installed("packaging"):
        run_pip(f"install {packaging_package}", "packaging")

    ver_PY = f"cp{sys.version_info.major}{sys.version_info.minor}"
    ver_SAGE = "2.2.0"
    ver_FLASH = "2.8.3"
    ver_TRITON = "3.9"  # upper bound
    ver_NUNCHAKU = "1.4.0"
    ver_TORCH, ver_CUDA = _torch_version()
    v_TORCH = ver_TORCH.rsplit(".", 1)[0]
    v_CUDA = f"{ver_CUDA[0:-1]}.{ver_CUDA[-1]}"

    if os.name == "nt":
        sage_package = os.environ.get("SAGE_PACKAGE", f"https://github.com/woct0rdho/SageAttention/releases/download/v{ver_SAGE}-windows.post6/sageattention-{ver_SAGE}+{ver_CUDA}torch2.10.0andhigher.post6-cp310-abi3-win_amd64.whl")
        flash_package = os.environ.get("FLASH_PACKAGE", f"https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.10.2/flash_attn-{ver_FLASH}+{ver_CUDA}torch{v_TORCH}-{ver_PY}-{ver_PY}-win_amd64.whl")
        triton_package = os.environ.get("TRITION_PACKAGE", f'"triton-windows<{ver_TRITON}"')  # quoted: run() uses shell=True and cmd.exe reads a bare < as a redirect
        nunchaku_package = os.environ.get("NUNCHAKU_PACKAGE", f"https://huggingface.co/tonera/vitoom-nunchaku/resolve/main/nunchaku-{ver_NUNCHAKU}%2B{v_CUDA}torch{v_TORCH}-{ver_PY}-{ver_PY}-win_amd64.whl")

    else:
        sage_package = os.environ.get("SAGE_PACKAGE", f"sageattention=={ver_SAGE}")
        flash_package = os.environ.get("FLASH_PACKAGE", f"https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.10.0/flash_attn-{ver_FLASH}+{ver_CUDA}torch{v_TORCH}-{ver_PY}-{ver_PY}-linux_x86_64.whl")
        triton_package = os.environ.get("TRITION_PACKAGE", f'"triton<{ver_TRITON}"')
        nunchaku_package = os.environ.get("NUNCHAKU_PACKAGE", f"https://huggingface.co/tonera/vitoom-nunchaku/resolve/main/nunchaku-{ver_NUNCHAKU}%2B{v_CUDA}torch{v_TORCH}-{ver_PY}-{ver_PY}-linux_x86_64.whl")

    if args.xformers and (not is_installed("xformers") or args.reinstall_xformers):
        run_pip(f"install -U -I --no-deps {xformers_package}", "xformers")
        startup_timer.record("install xformers")

    if args.sage:
        if not is_installed("triton"):
            try:
                run_pip(f"install -U -I --no-deps {triton_package}", "triton")
            except RuntimeError:
                print("Failed to install triton; Please manually install it")
            else:
                startup_timer.record("install triton")
        if not is_installed("sageattention"):
            try:
                run_pip(f"install -U -I --no-deps {sage_package}", "sageattention")
            except RuntimeError:
                print("Failed to install sageattention; Please manually install it")
            else:
                startup_timer.record("install sageattention")

    if args.flash and not is_installed("flash_attn"):
        try:
            run_pip(f"install {flash_package}", "flash_attn")
        except RuntimeError:
            print("Failed to install flash_attn; Please manually install it")
        else:
            startup_timer.record("install flash_attn")

    if args.sparge and not is_installed("spas_sage_attn"):
        install_sparge(ver_CUDA, triton_package)

    if args.nunchaku and not is_installed("nunchaku"):
        # the default URL names a wheel for this torch / Python: when none is published, say so instead of a pip 404
        problem = None if "NUNCHAKU_PACKAGE" in os.environ else nunchaku_wheel_problem(ver_CUDA, v_TORCH, ver_PY, driver_major)
        if problem:
            print(f"Skipped installing nunchaku: {problem}")
        else:
            try:
                run_pip(f"install {nunchaku_package}", "nunchaku")
            except RuntimeError:
                print("Failed to install nunchaku; Please manually install it")
            else:
                startup_timer.record("install nunchaku")

    if args.pynvml and not is_installed("pynvml"):
        run_pip(f"install {pynvml_package}", "pynvml")
        startup_timer.record("install pynvml")

    if args.ngrok and not is_installed("ngrok"):
        run_pip("install ngrok", "ngrok")
        startup_timer.record("install ngrok")

    if not os.path.isfile(requirements_file):
        requirements_file = os.path.join(script_path, requirements_file)

    if not requirements_met(requirements_file):
        run_pip(f'install -r "{requirements_file}"', "requirements")
        startup_timer.record("install requirements")

    if not args.skip_install:
        run_extensions_installers(settings_file=args.ui_settings_file)

    if args.update_all_extensions:
        git_pull_recursive(extensions_dir)
        startup_timer.record("update extensions")

    if not requirements_met(requirements_file):
        run_pip(f'install -r "{requirements_file}"', "requirements")
        startup_timer.record("enforce requirements")

    if not args.skip_install:
        build_webui()
        startup_timer.record("build web interface")

    if "--exit" in sys.argv:
        print("Exiting because of --exit argument")
        exit(0)


WEBUI_DIR = Path(script_path) / "webui"
WEBUI_SOURCES = ("package.json", "pnpm-lock.yaml", "pnpm-workspace.yaml", "index.html", "vite.config.ts", "tsconfig.json", "tsconfig.app.json", "tsconfig.node.json", "src", "public", "tools/pnpmfile.cjs", "tools/notices.mjs", "tools/build-stamp.mjs", "tools/shadcn-ui.LICENSE.txt", "tools/react-remove-scroll-bar.LICENSE.txt")
"""What the SPA build depends on (hashed into the build stamp); vite.config.ts
imports tools/notices.mjs, which reads the licence texts beside it, and pnpm resolves the
lockfile with tools/pnpmfile.cjs (pnpm-workspace.yaml). tools/build-stamp.mjs keeps the
same list: ``pnpm build`` writes the stamp too, so a build copied from elsewhere is current."""
WEBUI_STAMP = ".remi-build-stamp"
PNPM_FALLBACK = "pnpm@12"
"""pnpm run through npx when neither pnpm nor corepack is installed"""
NODE_REQUIREMENT = "Node.js 22.18+ or 24.11+"
"""What every tool of the SPA build supports: ``^22.18.0 || >=24.11.0`` (@babel/core 8, which the
React Compiler preset runs; Vite and rolldown take ``^20.19.0 || >=22.12.0``). The test derives it
from the ``engines`` in webui/pnpm-lock.yaml."""
NODE_HELP = f"Install {NODE_REQUIREMENT} (pnpm is optional: without it the launcher runs pnpm through Corepack (bundled with Node.js 24 and earlier) or npx)"


def node_version_problem(version: str) -> str | None:
    """Why ``node --version`` output ``version`` cannot build the SPA, or None."""

    match = re.match(r"v?(\d+)\.(\d+)", version.strip())
    if match is None:
        return None
    major, minor = int(match[1]), int(match[2])
    if (major == 22 and minor >= 18) or (major == 24 and minor >= 11) or major >= 25:
        return None
    return f"Node.js {version.strip()} cannot build the web interface: it needs {NODE_REQUIREMENT}"


def node_version(node: str) -> str | None:
    """``node --version`` (``v24.11.0``), or None when it cannot be read: the
    probe only adds a warning and never stops the build."""

    try:
        result = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=30)
        return result.stdout.strip() or None
    except Exception:
        return None


def webui_build_commands(*, which=None) -> list[list[str]] | None:
    """The commands that build the SPA, or None without Node.js. Always
    pnpm with the lockfile: installed, through corepack, or through npx."""

    import shutil

    which = which or shutil.which
    if which("node") is None:
        return None
    if pnpm := which("pnpm"):
        return [[pnpm, "install", "--frozen-lockfile"], [pnpm, "run", "build"]]
    if corepack := which("corepack"):
        return [[corepack, "pnpm", "install", "--frozen-lockfile"], [corepack, "pnpm", "run", "build"]]
    if npx := which("npx"):
        return [[npx, "--yes", PNPM_FALLBACK, "install", "--frozen-lockfile"], [npx, "--yes", PNPM_FALLBACK, "run", "build"]]
    return None


def webui_source_stamp(webui_dir: Path = WEBUI_DIR) -> str:
    """A hash of the SPA sources and lockfile: a build is current when its
    stamp matches. The same on every system (webui/tools/build-stamp.mjs
    computes it at build time): files in the order of their POSIX paths, with
    CRLF read as LF (a Windows checkout of the same sources)."""

    import hashlib

    digest = hashlib.sha256()
    for name in WEBUI_SOURCES:
        root = webui_dir / name
        files = [path for path in root.rglob("*") if path.is_file()] if root.is_dir() else [root] if root.is_file() else []
        for relative in sorted(path.relative_to(webui_dir).as_posix() for path in files):
            digest.update(relative.encode() + b"\0")
            digest.update(hashlib.sha256((webui_dir / relative).read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def build_webui(webui_dir: Path = WEBUI_DIR) -> bool:
    """Build the web interface (``webui/dist``) when it is missing or older
    than its sources (an update); returns whether a build is there. Without
    Node.js, says how to build it: the server still runs (the APIs work, the
    page explains the missing build)."""

    dist = webui_dir / "dist"
    built = (dist / "index.html").is_file()
    skip = os.environ.get("REMI_SKIP_WEBUI_BUILD", "").strip().lower() not in ("", "0", "false", "no", "off")
    if skip or not (webui_dir / "package.json").is_file():
        return built
    stamp = webui_source_stamp(webui_dir)
    stamp_file = dist / WEBUI_STAMP
    if built and stamp_file.is_file() and stamp_file.read_text().strip() == stamp:
        return True
    import shutil

    commands = webui_build_commands()
    if commands is None:
        if shutil.which("node") is None:
            missing = f"Node.js was not found. {NODE_HELP}, then restart or run `pnpm install --frozen-lockfile && pnpm build` in {webui_dir}."
        else:
            missing = f"Node.js was found but none of pnpm, corepack or npx. Install pnpm (or a Node.js that ships Corepack and npx), then restart or run `pnpm install --frozen-lockfile && pnpm build` in {webui_dir}."
        if built:
            print(f"The web interface may be out of date: {missing}")
            return True
        print(f"The web interface is not built: {missing}")
        return False
    node = shutil.which("node")
    version = node_version(node) if node else None
    if version and (problem := node_version_problem(version)):
        print(f"{problem}. The build may fail; update Node.js if it does.")
    print("Building the web interface (first start or update)...")
    for command in commands:
        result = subprocess.run(command, cwd=webui_dir, shell=False)
        if result.returncode != 0:
            print(f"Building the web interface failed ({shlex.join(command)} exited with {result.returncode}); the API still works.")
            return (dist / "index.html").is_file()
    if not (dist / "index.html").is_file():
        return False
    stamp_file.write_text(stamp)
    return True


class ModelRef(NamedTuple):
    arg_name: str
    relative_path: str


def configure_a1111_reference(a1111_home: Path):
    """Append model paths based on an existing A1111 installation"""

    refs = (
        ModelRef(arg_name="--embeddings-dir", relative_path="embeddings"),
        ModelRef(arg_name="--esrgan-models-path", relative_path="ESRGAN"),
        ModelRef(arg_name="--lora-dirs", relative_path="Lora"),
        ModelRef(arg_name="--ckpt-dirs", relative_path="Stable-diffusion"),
        ModelRef(arg_name="--text-encoder-dirs", relative_path="text_encoder"),
        ModelRef(arg_name="--vae-dirs", relative_path="VAE"),
        ModelRef(arg_name="--controlnet-dir", relative_path="ControlNet"),
        ModelRef(arg_name="--controlnet-preprocessor-models-dir", relative_path="ControlNetPreprocessor"),
    )

    for ref in refs:
        target_path = a1111_home / ref.relative_path
        if not target_path.exists():
            target_path = a1111_home / "models" / ref.relative_path
        if not target_path.exists():
            continue

        sys.argv.extend([ref.arg_name, str(target_path.absolute())])


def configure_comfy_reference(comfy_home: Path):
    """Append model paths based on an existing Comfy installation"""

    refs = (
        ModelRef(arg_name="--ckpt-dirs", relative_path="checkpoints"),
        ModelRef(arg_name="--ckpt-dirs", relative_path="diffusion_models"),
        ModelRef(arg_name="--ckpt-dirs", relative_path="unet"),
        ModelRef(arg_name="--text-encoder-dirs", relative_path="clip"),
        ModelRef(arg_name="--text-encoder-dirs", relative_path="text_encoders"),
        ModelRef(arg_name="--lora-dirs", relative_path="loras"),
        ModelRef(arg_name="--vae-dirs", relative_path="vae"),
        ModelRef(arg_name="--controlnet-dirs", relative_path="controlnet"),
    )

    for ref in refs:
        target_path = comfy_home / ref.relative_path
        if not target_path.exists():
            target_path = comfy_home / "models" / ref.relative_path
        if not target_path.exists():
            continue

        sys.argv.extend([ref.arg_name, str(target_path.absolute())])


def _configure_yaml(base: str, config: str | list, arg: str):
    if config is None:
        return
    if isinstance(config, str):
        config = [config]

    assert isinstance(config, list)

    for folder in config:
        path = os.path.abspath(os.path.normpath(os.path.join(base, folder)))
        if os.path.isdir(path):
            sys.argv.extend([arg, str(path)])


def configure_comfy_yaml(comfy_yaml: Path):
    """Append model paths based on an existing Comfy config"""

    import yaml

    with open(comfy_yaml, "r", encoding="utf-8") as file:
        configs: dict[str, dict[str, os.PathLike]] = yaml.safe_load(file)

    for config in configs.values():
        base = config.get("base_path", "")
        _configure_yaml(base, config.get("checkpoints", None), "--ckpt-dirs")
        _configure_yaml(base, config.get("diffusion_models", None), "--ckpt-dirs")
        _configure_yaml(base, config.get("unet", None), "--ckpt-dirs")
        _configure_yaml(base, config.get("clip", None), "--text-encoder-dirs")
        _configure_yaml(base, config.get("text_encoders", None), "--text-encoder-dirs")
        _configure_yaml(base, config.get("loras", None), "--lora-dirs")
        _configure_yaml(base, config.get("vae", None), "--vae-dirs")
        _configure_yaml(base, config.get("controlnet", None), "--controlnet-dirs")


def start():
    from modules import redact

    print(f"Launching {'API server' if '--nowebui' in sys.argv else 'Web UI'} with arguments: {shlex.join(redact.argv(sys.argv[1:]))}")

    from modules import logging_config

    logging_config.setup_logging(args.loglevel)

    import webui

    if "--nowebui" in sys.argv:
        webui.api_only()
    else:
        webui.webui()

    from modules_forge import main_thread

    main_thread.loop()


def dump_sysinfo():
    import datetime

    from modules import sysinfo

    text = sysinfo.get()
    filename = f"sysinfo-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d-%H-%M')}.json"

    with open(filename, "w", encoding="utf8") as file:
        file.write(text)

    return filename


VERSION_UID: Final[str] = "PY313"


def verify_version():
    """prompt user to do a clean reinstall"""
    settings_file: os.PathLike = args.ui_settings_file

    if not os.path.isfile(settings_file):
        # config.json does not exist on a fresh git clone, nor its folder
        # with a new --data-dir (the first thing written into it)
        os.makedirs(os.path.dirname(os.path.abspath(settings_file)), exist_ok=True)
        with open(settings_file, "w", encoding="utf8") as file:
            json.dump({"VERSION_UID": VERSION_UID}, file)
            return

    with open(settings_file, "r", encoding="utf8") as file:
        settings: dict[str, Any] = json.load(file)

    if settings.get("VERSION_UID", None) == VERSION_UID:
        return  # already up-to-date

    os.system("")

    import shutil

    w: int = shutil.get_terminal_size().columns
    R: Final[str] = "\033[0m"
    E: Final[str] = "\033[0;31m"
    Y: Final[str] = "\033[0;33m"
    B: Final[str] = "\033[0;36m"
    G: Final[str] = "\033[0;90m"
    T: Final[str] = " " * 7

    print("\n\n")
    print("=" * w)

    print(f"{Y}ALERT:{R} You are updating from an old version...")
    print(f"{T}The recent WebUI updates include breaking changes!")
    print(f"{T}Please perform a {E}clean reinstall{R}! Remember to {B}back up{R} the models!")
    print(f"{T}{G}(alternatively, simply remove the config.json and ui-config.json files){R}")

    print("=" * w)
    print("\n\n")

    input("Press Enter to Continue...")


def print_full_help() -> None:
    """Print ``--help`` including the flags that extension ``preload.py`` files add.

    Mirrors ``modules/shared_cmd_options.py``: installed extensions that are not
    disabled, then every bundled extension.
    """
    from modules import script_loading

    script_loading.preload_extensions(extensions_dir, cmd_args.parser, extension_list=list_extensions(args.ui_settings_file))
    script_loading.preload_extensions(extensions_builtin_dir, cmd_args.parser)
    cmd_args.parser.print_help()


if _help_requested:
    print_full_help()
    sys.exit(0)
