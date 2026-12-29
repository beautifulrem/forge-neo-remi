"""Exercise launcher selection without installing packages or starting the UI."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def load_launch_helpers():
    source = ast.parse((ROOT / "modules/launch_utils.py").read_text())
    names = {"default_torch_command", "default_torch_index_url", "default_cuda_flavor", "nvidia_driver_major", "_torch_version", "clear_restart_marker", "prepare_environment", "nunchaku_wheel_problem", "sparge_install_plan"}
    constants = {"CUDA_FLAVOR_MIN_DRIVER", "NUNCHAKU_WHEEL_BUILDS", "NUNCHAKU_WHEEL_PYTHONS"}
    nodes = [node for node in source.body if (isinstance(node, ast.FunctionDef) and node.name in names) or (isinstance(node, ast.Assign) and any(getattr(target, "id", None) in constants for target in node.targets))]
    namespace = {"os": os, "sys": sys, "re": __import__("re"), "subprocess": subprocess, "shutil": shutil}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "launch_utils.py", "exec"), namespace)
    return namespace


class TorchInstallTests(unittest.TestCase):
    def setUp(self):
        self.helpers = load_launch_helpers()

    def test_macos_uses_native_wheels_even_with_cuda_index_configured(self):
        with patch.dict(os.environ, {"TORCH_INDEX_URL": "https://example.invalid/cu130"}):
            command = self.helpers["default_torch_command"](platform="darwin")
            self.assertEqual(command, "pip install torch torchvision")

    def test_linux_and_windows_keep_upstream_cuda_versions(self):
        with patch.dict(os.environ, {"TORCH_INDEX_URL": "https://example.invalid/cu130"}):
            for platform in ("linux", "win32"):
                command = self.helpers["default_torch_command"](platform=platform)
                self.assertIn("torch==2.14.0+cu130", command)
                self.assertIn("torchvision==0.29.0+cu130", command)
                self.assertIn("--extra-index-url https://example.invalid/cu130", command)

    def test_the_cuda_build_follows_the_nvidia_driver(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TORCH_INDEX_URL", None)
            for driver, flavor in ((595, "cu130"), (580, "cu130"), (579, "cu126"), (535, "cu126"), (470, "cu126"), (None, "cu130")):
                for platform in ("linux", "win32"):
                    with self.subTest(driver=driver, platform=platform):
                        self.helpers["nvidia_driver_major"] = lambda: driver
                        command = self.helpers["default_torch_command"](platform=platform)
                        self.assertIn(f"torch==2.14.0+{flavor} torchvision==0.29.0+{flavor}", command)
                        self.assertIn(f"--extra-index-url https://download.pytorch.org/whl/{flavor}", command)
                        self.assertEqual(self.helpers["default_torch_index_url"](platform=platform), f"https://download.pytorch.org/whl/{flavor}")

    def test_driver_version_is_read_from_nvidia_smi(self):
        detect = self.helpers["nvidia_driver_major"]
        for stdout, returncode, expected in (("580.82.07\n", 0, 580), ("535.104.05\n560.1\n", 0, 535), ("", 9, None), ("NVIDIA-SMI has failed", 0, None)):
            with self.subTest(stdout=stdout), patch.object(subprocess, "run", return_value=SimpleNamespace(stdout=stdout, returncode=returncode)):
                self.assertEqual(detect(), expected)
        with patch.object(subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")):
            self.assertIsNone(detect())

    def test_nunchaku_uses_the_same_cuda_pair(self):
        # upstream a02a0516 dropped the older PyTorch pair for --nunchaku (Nunchaku 1.4.0 wheels follow torch)
        self.assertEqual(self.helpers["default_torch_command"](platform="linux").count("torch=="), 1)
        self.assertNotIn("2.11.0", self.helpers["default_torch_command"](platform="linux"))

    def test_nunchaku_wheel_exists_only_for_the_cu130_pair(self):
        # tonera/vitoom-nunchaku publishes 1.4.0 for cu13.0 + torch 2.14 only: the cu126 pair (driver < 580) has none
        problem = self.helpers["nunchaku_wheel_problem"]
        for python in ("cp311", "cp312", "cp313"):
            self.assertIsNone(problem("cu130", "2.14", python))
        for args, words in (
            (("cu126", "2.14", "cp313"), ("CUDA 12.6", "580", "--reinstall-torch")),
            (("cpu", "2.14", "cp313"), ("CUDA build",)),
            (("rocm7.0", "2.14", "cp313"), ("CUDA build",)),
            (("cu130", "2.15", "cp313"), ("PyTorch 2.15", "--reinstall-torch")),
            (("cu130", "2.14", "cp314"), ("cp314",)),
        ):
            with self.subTest(args=args):
                message = problem(*args)
                self.assertIsNotNone(message)
                for word in words:
                    self.assertIn(word, message)

    def test_nunchaku_remedy_follows_the_driver(self):
        # a cu126 PyTorch under a driver that already runs cu130 (installed before a driver update,
        # or by a custom TORCH_COMMAND) only needs --reinstall-torch; telling it to update the driver is wrong
        problem = self.helpers["nunchaku_wheel_problem"]
        for driver, wanted, unwanted in (
            (595, ("--reinstall-torch --nunchaku", "595", "TORCH_COMMAND"), ("update the NVIDIA driver",)),
            (580, ("--reinstall-torch --nunchaku", "580"), ("update the NVIDIA driver",)),
            (550, ("update the NVIDIA driver to 580", "this one is 550", "--reinstall-torch --nunchaku"), ()),
            (None, ("update the NVIDIA driver to 580", "--reinstall-torch --nunchaku"), ("this one is",)),
        ):
            with self.subTest(driver=driver):
                message = problem("cu126", "2.14", "cp313", driver)
                for word in wanted:
                    self.assertIn(word, message)
                for word in unwanted:
                    self.assertNotIn(word, message)

    def test_nunchaku_skip_message_names_this_driver(self):
        printed = []
        self.helpers.update(
            script_path=tempfile.gettempdir(),
            startup_timer=SimpleNamespace(record=lambda label: None),
            git_tag=lambda: "test",
            python=sys.executable,
            run=lambda *a, **k: "",
            run_pip=lambda command, desc=None, **k: None,
            is_installed=lambda name: name != "nunchaku",
            check_python_version=lambda: None,
            requirements_met=lambda path: True,
            run_extensions_installers=lambda **k: None,
            nvidia_driver_major=lambda: 590,
            print=printed.append,
        )
        self.helpers["args"] = SimpleNamespace(nunchaku=True, skip_python_version_check=True, reinstall_torch=False, skip_torch_cuda_test=True, xformers=False, sage=False, flash=False, sparge=False, pynvml=False, ngrok=False, skip_install=True, ui_settings_file="", reinstall_xformers=False)
        with patch("importlib.metadata.version", return_value="2.14.0+cu126"), patch.object(sys, "platform", "linux"), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NUNCHAKU_PACKAGE", None)
            try:
                self.helpers["prepare_environment"]()
            except Exception:  # noqa: BLE001 - only the nunchaku step matters here
                pass
        skipped = [line for line in printed if isinstance(line, str) and line.startswith("Skipped installing nunchaku")]
        self.assertEqual(len(skipped), 1)
        self.assertIn("(590)", skipped[0])
        self.assertNotIn("update the NVIDIA driver", skipped[0])

    def test_nunchaku_skips_pip_without_a_published_wheel(self):
        pips = []
        printed = []
        self.helpers.update(
            script_path=tempfile.gettempdir(),
            startup_timer=SimpleNamespace(record=lambda label: None),
            git_tag=lambda: "test",
            python=sys.executable,
            run=lambda *a, **k: "",
            run_pip=lambda command, desc=None, **k: pips.append(command),
            is_installed=lambda name: name != "nunchaku",
            check_python_version=lambda: None,
            requirements_met=lambda path: True,
            run_extensions_installers=lambda **k: None,
            print=printed.append,
        )
        self.helpers["args"] = SimpleNamespace(nunchaku=True, sparge=False, skip_python_version_check=True, reinstall_torch=False, skip_torch_cuda_test=True, xformers=False, sage=False, flash=False, pynvml=False, ngrok=False, skip_install=True, ui_settings_file="", reinstall_xformers=False)
        for torch_version, installs in (("2.14.0+cu126", False), ("2.14.0+cu130", True)):
            pips.clear()
            with self.subTest(torch=torch_version), patch("importlib.metadata.version", return_value=torch_version), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NUNCHAKU_PACKAGE", None)
                try:
                    self.helpers["prepare_environment"]()
                except Exception:  # noqa: BLE001 - only the nunchaku step matters here
                    pass
                self.assertEqual(any("nunchaku" in command for command in pips), installs)

    def test_native_and_accelerator_version_strings(self):
        versions = {
            "2.13.0": ("2.13.0", "cpu"),
            "2.13.0+cu130": ("2.13.0", "cu130"),
            "2.10.0.dev20251111+cu130": ("2.10.0", "cu130"),
            "2.13.0.dev20260930": ("2.13.0", "cpu"),
            "2.13.0+rocm7.0": ("2.13.0", "rocm7.0"),
        }
        for version, expected in versions.items():
            with self.subTest(version=version), patch("importlib.metadata.version", return_value=version):
                self.assertEqual(self.helpers["_torch_version"](), expected)

    def test_custom_torch_command_reaches_installer_unchanged(self):
        class InstallationCaptured(Exception):
            pass

        commands = []

        def capture(command, *args, **kwargs):
            commands.append(command)
            raise InstallationCaptured

        with tempfile.TemporaryDirectory() as directory:
            self.helpers.update(
                script_path=directory,
                startup_timer=SimpleNamespace(record=lambda label: None),
                git_tag=lambda: "test",
                python="/custom/python",
                run=capture,
            )
            for nunchaku in (False, True):
                self.helpers["args"] = SimpleNamespace(nunchaku=nunchaku, skip_python_version_check=True, reinstall_torch=True)
                with self.subTest(nunchaku=nunchaku), patch.dict(os.environ, {"TORCH_COMMAND": "pip install custom-torch"}):
                    with self.assertRaises(InstallationCaptured):
                        self.helpers["prepare_environment"]()
                self.assertEqual(commands[-1], '"/custom/python" -m pip install custom-torch')


class SpargeInstallTests(unittest.TestCase):
    """``--sparge``: SpargeAttn (spas_sage_attn) for the RadialAttention extension, from one commit
    of woct0rdho's fork: the published wheel on Windows, a source build elsewhere."""

    COMMIT = "1af24c88998b963e2a3280254f53fa0f91e98e5d"

    def setUp(self):
        self.plan = load_launch_helpers()["sparge_install_plan"]
        self.tools = {"nvcc": "/usr/local/cuda/bin/nvcc", "g++": "/usr/bin/g++", "gcc": "/usr/bin/gcc"}

    def which(self, name):
        return self.tools.get(name)

    def test_windows_installs_the_stable_abi_wheel_of_the_torch_cuda(self):
        for cuda, wheel in (("cu130", "cu130"), ("cu126", "cu128")):
            with self.subTest(cuda=cuda):
                command, env, problem = self.plan(True, cuda, {}, which=self.which)
                self.assertIsNone(problem)
                self.assertIsNone(env)
                self.assertEqual(command, f"install -U --no-deps https://github.com/woct0rdho/SpargeAttn/releases/download/v0.1.0-windows.post4/spas_sage_attn-0.1.0+{wheel}torch2.9.0andhigher.post4-cp39-abi3-win_amd64.whl")

    def test_linux_builds_the_pinned_commit_against_the_installed_torch(self):
        command, env, problem = self.plan(False, "cu130", {"PATH": "/usr/bin"}, which=self.which)
        self.assertIsNone(problem)
        # no build isolation: pip would build against another torch in a throwaway environment
        self.assertEqual(command, f'install --no-build-isolation --no-deps "spas_sage_attn@git+https://github.com/woct0rdho/SpargeAttn@{self.COMMIT}"')
        # nvcc's own pre-include, which only its preprocessing passes see: -Xcompiler -include,cassert
        # (the upstream flag) also reached the host compile of the preprocessed file ("redefinition
        # of 'void std::__terminate()'"), and without it CUDA 13's cuda_fp8.hpp lacks assert
        self.assertEqual(env["NVCC_APPEND_FLAGS"], "--pre-include cassert")
        self.assertEqual((env["CXX"], env["CC"]), ("g++", "gcc"))
        self.assertEqual(env["PATH"], "/usr/bin")

    def test_linux_keeps_the_users_compiler_and_nvcc_flags(self):
        _, env, _ = self.plan(False, "cu126", {"CXX": "g++-12", "CC": "gcc-12", "NVCC_APPEND_FLAGS": "--threads 4"}, which=self.which)
        self.assertEqual(env["NVCC_APPEND_FLAGS"], "--threads 4 --pre-include cassert")
        self.assertEqual((env["CXX"], env["CC"]), ("g++-12", "gcc-12"))
        _, env, _ = self.plan(False, "cu130", {"NVCC_APPEND_FLAGS": "-include cassert"}, which=self.which)
        self.assertEqual(env["NVCC_APPEND_FLAGS"], "-include cassert")

    def test_without_nvcc_or_cuda_nothing_is_built(self):
        del self.tools["nvcc"]
        command, _, problem = self.plan(False, "cu130", {}, which=self.which)
        self.assertIsNone(command)
        self.assertIn("CUDA toolkit", problem)
        with tempfile.TemporaryDirectory() as home:
            os.makedirs(os.path.join(home, "bin"))
            open(os.path.join(home, "bin", "nvcc"), "w").close()
            command, _, problem = self.plan(False, "cu130", {"CUDA_HOME": home}, which=self.which)
            self.assertIsNone(problem)
        command, _, problem = self.plan(False, "cpu", {}, which=self.which)
        self.assertIsNone(command)
        self.assertIn("CUDA build of PyTorch", problem)

    def test_sparge_package_overrides_the_default(self):
        for nt in (True, False):
            command, env, problem = self.plan(nt, "cu130", {"SPARGE_PACKAGE": "/wheels/spas_sage_attn-0.1.0-cp313-cp313-linux_x86_64.whl"}, which=lambda name: None)
            self.assertIsNone(problem)
            self.assertIn("/wheels/spas_sage_attn-0.1.0-cp313-cp313-linux_x86_64.whl", command)

    def test_the_flag_reaches_the_installer(self):
        source = (ROOT / "modules/launch_utils.py").read_text()
        self.assertIn('if args.sparge and not is_installed("spas_sage_attn"):\n        install_sparge(ver_CUDA, triton_package)', source.replace("\r\n", "\n"))
        self.assertIn('"--sparge"', (ROOT / "backend/args.py").read_text())


@unittest.skipUnless(os.name == "posix", "Unix launcher")
class StartupVersionCheckTests(unittest.TestCase):
    """The startup check (``initialize.check_versions`` → ``errors.check_versions``)
    warns below the torch the launcher installs: upstream a02a0516 raised both to
    2.14.0, and Remi's former copy of the check in ``initialize.py`` stayed at 2.13.0."""

    def setUp(self):
        sys.path.insert(0, str(ROOT))
        self.addCleanup(sys.path.remove, str(ROOT))
        from modules import errors

        self.errors = errors
        pin = re.search(r"torch==(\d+)\.(\d+)\.(\d+)", load_launch_helpers()["default_torch_command"](platform="linux"))
        self.pin = tuple(int(part) for part in pin.groups())

    def warnings_for(self, torch_version):
        import torch

        messages = []
        with (
            patch.object(torch, "__version__", torch_version),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(self.errors, "print_error_explanation", messages.append),
        ):
            self.errors.check_versions()
        return messages

    def test_expected_torch_is_the_launcher_pin(self):
        major, minor, patch_ = self.pin
        self.assertEqual(self.warnings_for(f"{major}.{minor}.{patch_}+cu130"), [])
        self.assertEqual(len(self.warnings_for(f"{major}.{minor - 1}.99+cu130")), 1)

    def test_initialize_delegates_to_errors(self):
        source = ast.parse((ROOT / "modules/initialize.py").read_text())
        check = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "check_versions")
        calls = {ast.unparse(node.func) for node in ast.walk(check) if isinstance(node, ast.Call)}
        self.assertIn("errors.check_versions", calls)
        self.assertNotIn("expected_torch", ast.unparse(check))


@unittest.skipUnless(os.name == "posix", "Unix launcher (webui.sh)")
class UnixLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="remi launch ")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / "repository with spaces"
        self.bin = self.base / "bin"
        self.repo.mkdir()
        self.bin.mkdir()
        for name in ("webui.sh", "webui-user.sh"):
            shutil.copy2(ROOT / name, self.repo / name)
        self.log = self.base / "calls.txt"
        self.env = dict(os.environ)
        for name in ("PYTHON", "VENV_DIR", "SKIP_VENV", "COMMANDLINE_ARGS", "SD_WEBUI_RESTARTING"):
            self.env.pop(name, None)
        # Only the stubs should determine whether Python 3.13 and uv are available.
        # A real interpreter on PATH would create a venv and run pip in the missing-Python cases.
        for name in ("bash", "cat", "cp", "dirname", "mkdir"):
            utility = shutil.which(name, path=os.defpath)
            self.assertIsNotNone(utility, name)
            (self.bin / name).symlink_to(utility)
        self.env.update(PATH=str(self.bin), TASK_LAUNCH_LOG=str(self.log))
        self.python_stub = self.base / "python stub"
        self.write_executable(self.python_stub, '''#!/bin/bash
echo "$0|$PWD|$*|${COMMANDLINE_ARGS:-}" >> "$TASK_LAUNCH_LOG"
if [ "$1" = "-c" ] && [[ "$2" == *sys.executable* ]]; then
    echo "$0"
fi
if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
    mkdir -p "$3/bin"
    cp "$0" "$3/bin/python"
    echo ':' > "$3/bin/activate"
fi
''')
        self.env["TASK_TEST_PYTHON_STUB"] = str(self.python_stub)
        self.write_executable(self.bin / "python3", "#!/bin/bash\nexit 1\n")

    def write_executable(self, path, source):
        path.write_text(source)
        path.chmod(0o755)

    def add_python313(self):
        shutil.copy2(self.python_stub, self.bin / "python3.13")

    def add_uv(self, found_python=""):
        self.env["TASK_FOUND_PYTHON"] = str(found_python)
        self.write_executable(self.bin / "uv", '''#!/bin/bash
echo "uv|$PWD|$*" >> "$TASK_LAUNCH_LOG"
if [ "$1" = "python" ] && [ "$2" = "find" ]; then
    [ -n "$TASK_FOUND_PYTHON" ] || exit 1
    echo "$TASK_FOUND_PYTHON"
elif [ "$1" = "venv" ]; then
    mkdir -p "$2/bin"
    cp "$TASK_TEST_PYTHON_STUB" "$2/bin/python"
    echo ':' > "$2/bin/activate"
else
    exit 1
fi
''')

    def run_launcher(self, name="webui.sh", *args):
        return subprocess.run(["/bin/bash", str(self.repo / name), *args], cwd=self.base, env=self.env, capture_output=True, text=True, timeout=10)

    def calls(self):
        return self.log.read_text() if self.log.exists() else ""

    def assert_launched(self, result, python):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"{python}|{self.repo}|launch.py", self.calls())

    def test_prefers_python313_over_old_system_python(self):
        self.add_python313()
        result = self.run_launcher("webui.sh", "--api")
        self.assert_launched(result, self.repo / "venv/bin/python")
        self.assertIn(f"{self.bin / 'python3.13'}|{self.repo}|-m venv", self.calls())
        self.assertIn("launch.py --api", self.calls())

    def test_reuses_existing_venv_without_creating_one(self):
        venv = self.repo / "venv/bin"
        venv.mkdir(parents=True)
        shutil.copy2(self.python_stub, venv / "python")
        (venv / "activate").write_text(":\n")
        self.assert_launched(self.run_launcher(), venv / "python")
        self.assertNotIn("-m venv", self.calls())

    def test_explicit_interpreter_and_venv_path_with_spaces(self):
        self.add_python313()
        self.env.update(PYTHON=str(self.python_stub), VENV_DIR=str(self.base / "custom venv"))
        self.assert_launched(self.run_launcher(), self.base / "custom venv/bin/python")
        self.assertIn(f"{self.python_stub}|{self.repo}|-m venv", self.calls())

    def test_uv_finds_an_installed_python313(self):
        self.add_uv(self.python_stub)
        self.assert_launched(self.run_launcher(), self.repo / "venv/bin/python")
        self.assertIn("python find --offline 3.13", self.calls())
        self.assertNotIn("uv|" + str(self.repo) + "|venv", self.calls())

    def test_uv_creates_seeded_python313_environment(self):
        self.add_uv()
        self.assert_launched(self.run_launcher(), self.repo / "venv/bin/python")
        self.assertIn(f"venv {self.repo / 'venv'} --python 3.13 --seed", self.calls())

    def test_skip_venv_uses_selected_python(self):
        self.add_python313()
        self.env["SKIP_VENV"] = "1"
        self.assert_launched(self.run_launcher(), self.bin / "python3.13")
        self.assertNotIn("-m venv", self.calls())

    def test_disabled_venv_does_not_download_python(self):
        self.add_uv()
        self.env["VENV_DIR"] = "-"
        result = self.run_launcher()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Python 3.13 was not found", result.stdout)
        self.assertNotIn("|venv", self.calls())
        self.assertNotIn("launch.py", self.calls())

    def test_missing_python313_fails_before_creating_venv(self):
        result = self.run_launcher()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Python 3.13 was not found", result.stdout)
        self.assertFalse((self.repo / "venv").exists())

    def test_settings_are_loaded_from_repo_when_called_elsewhere(self):
        (self.repo / "webui.settings.sh").write_text(f'export PYTHON="{self.python_stub}"\nexport SKIP_VENV=1\nexport COMMANDLINE_ARGS="--api"\n')
        self.assert_launched(self.run_launcher(), self.python_stub)
        self.assertIn("|launch.py|--api", self.calls())

    def test_user_wrapper_keeps_arguments_and_custom_flags(self):
        self.add_python313()
        self.env.update(SKIP_VENV="1", COMMANDLINE_ARGS="--api")
        self.assert_launched(self.run_launcher("webui-user.sh", "--port", "7870"), self.bin / "python3.13")
        self.assertIn("|launch.py --port 7870|--api", self.calls())


class VerifyVersionTests(unittest.TestCase):
    """``verify_version`` writes config.json first thing at startup: a new
    ``--data-dir`` did not exist yet and launch.py died with FileNotFoundError."""

    def load(self, settings_file):
        source = ast.parse((ROOT / "modules/launch_utils.py").read_text())
        nodes = [node for node in source.body if (isinstance(node, ast.FunctionDef) and node.name == "verify_version") or (isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "VERSION_UID")]
        namespace = {"os": os, "json": __import__("json"), "Any": object, "Final": object, "args": SimpleNamespace(ui_settings_file=str(settings_file))}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "launch_utils.py", "exec"), namespace)
        return namespace

    def test_a_new_data_dir_is_created(self):
        import json

        with tempfile.TemporaryDirectory() as root:
            settings = Path(root, "new", "data-dir", "config.json")
            helpers = self.load(settings)
            helpers["verify_version"]()
            self.assertEqual(json.loads(settings.read_text()), {"VERSION_UID": helpers["VERSION_UID"]})
            # the next start finds it up to date
            helpers["verify_version"]()


if __name__ == "__main__":
    unittest.main()
