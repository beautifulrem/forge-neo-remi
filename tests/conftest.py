import atexit
import os
import shutil
import sys
import tempfile

# The WebUI parses sys.argv when modules.shared is first imported; keep
# pytest's own arguments away from it, and give it a settings file of its
# own: a test that saved options without redirecting shared.config_filename
# once rewrote the owner's config.json (test_settings_file_isolation.py).
# COMMANDLINE_ARGS (added to sys.argv by modules.paths_internal) could name
# another file, so it goes.
_SETTINGS_DIR = tempfile.mkdtemp(prefix="remi-tests-settings-")
atexit.register(shutil.rmtree, _SETTINGS_DIR, True)
os.environ.pop("COMMANDLINE_ARGS", None)
sys.argv = sys.argv[:1] + ["--ui-settings-file", os.path.join(_SETTINGS_DIR, "config.json")]
# As modules_forge/initialization.py does at startup (huggingface_guess, k_diffusion, ...)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "modules_forge", "packages"))

# The modules that read sys.argv read it now, before a test file that resets it
# (test_anima_reference_size.py, the *_harness.py helpers) is collected first.
import modules.launch_utils  # noqa: E402,F401
import modules.shared_cmd_options  # noqa: E402,F401
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _a_windows_cxx_for_the_compile_precheck(monkeypatch):
    """The compile script refuses per-block compile on Windows without Inductor's C++ compiler
    ($CXX, default MSVC ``cl``); the tests stub torch.compile, so any executable stands for it.
    A test of the precheck itself sets or clears CXX."""
    if sys.platform == "win32":
        monkeypatch.setenv("CXX", sys.executable)


@pytest.fixture(autouse=True)
def _fresh_api_auth_throttle():
    """Failed --api-auth logins are counted process-wide; tests start clean."""
    from remi.server.auth import API_AUTH_THROTTLE

    API_AUTH_THROTTLE._failures.clear()
    yield


@pytest.fixture(scope="module")
def webui():
    from remi.testing import webui_state

    with webui_state() as state:
        yield state


@pytest.fixture
def server(webui, tmp_path):
    from remi.server.testing import server_app

    with server_app(tmp_path) as server:
        yield server


@pytest.fixture
def fresh_online_lora_leases(monkeypatch):
    from backend.args import dynamic_args
    from modules import anima_online_lora as leases

    monkeypatch.setattr(leases, "_leases", set())
    monkeypatch.setattr(leases, "_user_setting", None)
    monkeypatch.setattr(dynamic_args, "online_lora", False)


@pytest.fixture
def clean_pages_registry():
    from remi import pages

    pages.clear()
    yield
    pages.clear()


_DYNAMIC_ARG_FLAGS = ("kontext", "qwen", "edit", "qwen21", "nunchaku", "klein", "wan", "pid", "anima", "krea2", "moss", "flux3", "fibo", "zimage_omni")


@pytest.fixture
def clean_dynamic_args(monkeypatch):
    from backend.args import dynamic_args

    monkeypatch.setattr(dynamic_args, "ref_latents", [])
    for flag in _DYNAMIC_ARG_FLAGS:
        monkeypatch.setattr(dynamic_args, flag, False)
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if hasattr(item.config, "workerinput") and report.sections:
        report.sections = [
            (
                name.encode("utf-8", "replace").decode("utf-8"),
                text.encode("utf-8", "replace").decode("utf-8"),
            )
            for name, text in report.sections
        ]
