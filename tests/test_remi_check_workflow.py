"""Path filtering and torch-free SPA job checks for ``.github/workflows/check.yml``."""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "check.yml"
REQUIREMENTS_PATH = ROOT / "requirements.txt"
REQUIREMENTS_DEV_PATH = ROOT / "requirements-dev.txt"
MINIMAL_WEBUI_PACKAGES = ("pytest", "fastapi", "starlette", "pydantic", "pydantic-core", "httpx", "Pillow")


def _load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    triggers = workflow.get("on")
    if triggers is None:
        triggers = workflow[True]
    return triggers


def _filter_step(workflow: dict) -> dict:
    steps = workflow["jobs"]["changes"]["steps"]
    return next(step for step in steps if str(step.get("uses", "")).startswith("dorny/paths-filter@"))


def _parse_filters(workflow: dict) -> dict[str, list[str]]:
    raw = _filter_step(workflow)["with"]["filters"]
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return {key: [str(pattern) for pattern in patterns] for key, patterns in parsed.items()}


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    assert not pattern.startswith("!"), f"negated pattern {pattern!r} requires non-default quantifier"
    assert "{" not in pattern and "}" not in pattern, f"unsupported brace pattern {pattern!r}"
    parts: list[str] = [r"\A"]
    i = 0
    n = len(pattern)
    while i < n:
        if pattern.startswith("**/", i):
            parts.append("(?:.+/)?")
            i += 3
        elif pattern[i : i + 2] == "**":
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    parts.append(r"\Z")
    return re.compile("".join(parts))


def _matches_any(patterns: list[str], rel_path: str) -> bool:
    return any(_glob_to_regex(pattern).fullmatch(rel_path) is not None for pattern in patterns)


def _pinned_versions() -> dict[str, str]:
    pins: dict[str, str] = {}
    for req in (REQUIREMENTS_PATH, REQUIREMENTS_DEV_PATH):
        for match in re.finditer(r"^([A-Za-z0-9_.-]+)==([^\s;#]+)", req.read_text(encoding="utf-8"), re.M):
            pins[match[1].lower()] = match[2]
    return pins


def _load_webui_python_pins_module():
    spec = importlib.util.spec_from_file_location("webui_python_pins", ROOT / "tools" / "webui_python_pins.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_upstream_crlf_manifest() -> list[str]:
    spec = importlib.util.spec_from_file_location("check_line_endings", ROOT / "tools" / "check_line_endings.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_manifest(str(ROOT / "tools" / "upstream_crlf.txt"))


def test_workflow_triggers_permissions_and_sha_pinning():
    raw_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    workflow = _load_workflow()
    triggers = _triggers(workflow)

    assert triggers["push"]["branches"] == ["remi"]
    assert "pull_request" in triggers
    assert "workflow_dispatch" in triggers

    workflow_perms = workflow.get("permissions", {})
    changes_perms = workflow["jobs"]["changes"].get("permissions", {})
    assert workflow_perms.get("contents") == "read"
    assert workflow_perms.get("pull-requests") == "read" or (changes_perms.get("contents") == "read" and changes_perms.get("pull-requests") == "read")

    uses = re.findall(r"uses: (\S+)", raw_text)
    assert uses and all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", use) for use in uses), uses
    assert any(use.startswith("dorny/paths-filter@") for use in uses), uses


def test_changes_job_handles_push_pull_request_and_workflow_dispatch():
    workflow = _load_workflow()
    jobs = workflow["jobs"]
    changes = jobs["changes"]

    assert "workflow_dispatch" in str(changes["if"])
    assert "!=" in str(changes["if"])
    assert set(changes["outputs"]) >= {"python", "webui"}

    checkout_steps = [step for step in changes["steps"] if str(step.get("uses", "")).startswith("actions/checkout@")]
    assert len(checkout_steps) == 1
    checkout = checkout_steps[0]
    assert "github.event_name == 'push'" in str(checkout["if"])
    assert checkout["with"]["fetch-depth"] == 0 or int(checkout["with"]["fetch-depth"]) >= 2
    assert checkout["with"]["persist-credentials"] is False

    filter_step = _filter_step(workflow)
    base_expr = str(filter_step["with"].get("base", ""))
    assert "github.event_name == 'push'" in base_expr and "github.ref" in base_expr

    for job_name, output_name in (("python", "python"), ("webui", "webui"), ("webui-e2e", "webui")):
        job = jobs[job_name]
        needs = job["needs"]
        assert needs == "changes" or (isinstance(needs, list) and "changes" in needs)
        condition = str(job["if"])
        assert "always()" in condition
        assert "!cancelled()" in condition
        assert "github.event_name == 'workflow_dispatch'" in condition
        assert "needs.changes.result == 'success'" in condition
        assert f"needs.changes.outputs.{output_name} == 'true'" in condition


def test_webui_job_does_not_install_torch_or_full_backend_requirements():
    workflow = _load_workflow()
    webui_job = workflow["jobs"]["webui"]
    assert webui_job["runs-on"] == "ubuntu-latest"
    webui_steps = webui_job["steps"]

    for step in webui_steps:
        run_cmd = str(step.get("run", ""))
        assert "torch" not in run_cmd, run_cmd
        assert "requirements.txt" not in run_cmd, run_cmd
        assert "requirements-dev.txt" not in run_cmd, run_cmd
        assert "playwright" not in run_cmd, run_cmd
        uses = str(step.get("uses", ""))
        assert not uses.startswith("actions/cache@"), step
        if uses.startswith("astral-sh/setup-uv@"):
            cache_glob = str(step.get("with", {}).get("cache-dependency-glob", ""))
            assert "requirements.txt" in cache_glob.splitlines()
            assert "requirements-dev.txt" in cache_glob.splitlines()

    install_step = next(step for step in webui_steps if "uv pip install" in str(step.get("run", "")))
    install_cmd = str(install_step["run"])
    assert "tools/webui_python_pins.py" in install_cmd, install_cmd
    assert "-r " in install_cmd, install_cmd

    helper = _load_webui_python_pins_module()
    assert tuple(helper.MINIMAL_WEBUI_PACKAGES) == MINIMAL_WEBUI_PACKAGES
    pins = _pinned_versions()
    expected_pins = [f"{pkg}=={pins[pkg.lower()]}" for pkg in MINIMAL_WEBUI_PACKAGES]
    resolved = helper.resolve_pins()
    assert resolved == expected_pins
    assert all("torch" not in pin.lower() for pin in resolved)

    checks_step = next(step for step in webui_steps if "tools/check.sh" in str(step.get("run", "")))
    assert str(checks_step["run"]).strip() == "tools/check.sh --only pnpm,i18n:spa,api-docs,perf --strict"
    assert checks_step["env"]["PYTHON"] == ".venv/bin/python"

    upload_step = next(step for step in webui_steps if str(step.get("uses", "")).startswith("actions/upload-artifact@"))
    assert upload_step["if"] == "failure()"
    assert upload_step["with"]["name"] == "webui-check-logs"


def test_webui_python_pins_helper_cli_and_edge_cases(tmp_path: Path):
    helper = _load_webui_python_pins_module()
    pins = _pinned_versions()
    expected_pins = [f"{pkg}=={pins[pkg.lower()]}" for pkg in MINIMAL_WEBUI_PACKAGES]

    out_file = tmp_path / "webui-python-pins.txt"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "webui_python_pins.py"), "--output", str(out_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_file.read_text(encoding="utf-8").splitlines() == expected_pins

    # Updated requirements (e.g. Dependabot bumping starlette) are reflected automatically
    req_main = tmp_path / "requirements.txt"
    req_dev = tmp_path / "requirements-dev.txt"
    req_main.write_text(
        "Pillow==13.0.0\nfastapi==0.136.3\nstarlette==1.11.2\npydantic==2.10.6\npydantic-core==2.27.2\ntorch\n",
        encoding="utf-8",
    )
    req_dev.write_text("httpx==0.28.1\npytest==9.1.1\nruff==0.17.0\n", encoding="utf-8")
    updated = helper.resolve_pins(requirement_files=(req_main, req_dev))
    assert "starlette==1.11.2" in updated
    assert len(updated) == len(MINIMAL_WEBUI_PACKAGES)
    assert all("torch" not in pin.lower() and "ruff" not in pin.lower() for pin in updated)

    # Missing exact == pin (including non-== specifiers) fails fast
    req_missing = tmp_path / "requirements-missing.txt"
    req_missing.write_text(
        "Pillow==13.0.0\nfastapi==0.136.3\nstarlette>=1.11.2\npydantic==2.10.6\npydantic-core==2.27.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="starlette"):
        helper.resolve_pins(requirement_files=(req_missing, req_dev))

    fail_proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "webui_python_pins.py"), "--requirements", str(req_missing), str(req_dev)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode != 0
    assert "starlette" in fail_proc.stderr

    # A range or an environment-dependent pin is not an unconditional exact version.
    for requirement in ("starlette==1.*", 'starlette==1.11.2; python_version < "3.10"', "starlette==1.11.2,!=1.11.2"):
        req_missing.write_text(req_main.read_text(encoding="utf-8").replace("starlette==1.11.2", requirement), encoding="utf-8")
        with pytest.raises(ValueError, match="starlette"):
            helper.resolve_pins(requirement_files=(req_missing, req_dev))

    # Conflicting exact == pins across files fail fast
    req_conflict = tmp_path / "requirements-conflict.txt"
    req_conflict.write_text("httpx==0.28.1\npytest==9.1.1\nstarlette==1.10.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting"):
        helper.resolve_pins(requirement_files=(req_main, req_conflict))


def test_webui_e2e_job_shards_playwright_without_python_or_torch():
    workflow = _load_workflow()
    e2e_job = workflow["jobs"]["webui-e2e"]

    assert e2e_job["runs-on"] == "ubuntu-latest"
    strategy = e2e_job["strategy"]
    assert strategy["fail-fast"] is False
    assert strategy["matrix"]["shard"] == [1, 2, 3]

    e2e_steps = e2e_job["steps"]
    for step in e2e_steps:
        run_cmd = str(step.get("run", ""))
        uses = str(step.get("uses", ""))
        assert "torch" not in run_cmd, run_cmd
        assert "requirements.txt" not in run_cmd, run_cmd
        assert "requirements-dev.txt" not in run_cmd, run_cmd
        assert "uv venv" not in run_cmd, run_cmd
        assert "uv pip install" not in run_cmd, run_cmd
        assert not uses.startswith("astral-sh/setup-uv@"), step

    node_step = next(step for step in e2e_steps if str(step.get("uses", "")).startswith("actions/setup-node@"))
    assert node_step["with"]["cache"] == "pnpm"

    cache_step = next(step for step in e2e_steps if str(step.get("uses", "")).startswith("actions/cache@"))
    assert cache_step["with"]["path"] == "~/.cache/ms-playwright"

    checks_step = next(step for step in e2e_steps if "tools/check.sh" in str(step.get("run", "")))
    assert str(checks_step["run"]).strip() == "tools/check.sh --only e2e --e2e-shard ${{ matrix.shard }}/3 --strict"
    assert checks_step["env"]["CI"] == "1"
    assert "PYTHON" not in checks_step["env"]

    upload_step = next(step for step in e2e_steps if str(step.get("uses", "")).startswith("actions/upload-artifact@"))
    assert upload_step["if"] == "failure()"
    assert upload_step["with"]["name"] == "webui-e2e-logs-shard-${{ matrix.shard }}"
    assert upload_step["with"]["include-hidden-files"] is True
    upload_path = str(upload_step["with"]["path"])
    assert "remi-check" in upload_path
    assert "webui/node_modules/.e2e-results" in upload_path
    assert "webui/node_modules/.e2e-report" in upload_path


@pytest.mark.parametrize(
    ("rel_path", "expect_python", "expect_webui"),
    [
        # Pure frontend changes -> webui only
        ("webui/src/components/Button.tsx", False, True),
        ("webui/src/styles/app.css", False, True),
        ("webui/src/pages/Txt2ImgPage.tsx", False, True),
        ("webui/src/features/lightbox/Lightbox.tsx", False, True),
        ("webui/tests/e2e/smoke.spec.ts", False, True),
        ("webui/src/App.test.tsx", False, True),
        ("webui/src/features/errors/error-text.test.ts", False, True),
        ("webui/tools/perf/budget.json", False, True),
        ("webui/tools/vite-config.test.mjs", False, True),
        ("webui/src/widgets/sigma-curve/SigmaCurve.tsx", False, True),
        # Pure backend/docs/tests changes -> python only
        ("backend/loader.py", True, False),
        ("modules/shared_options.py", True, False),
        ("modules_forge/forge_sampler.py", True, False),
        ("remi/server/routes/core.py", True, False),
        ("extensions-builtin/sd_forge_lora/networks.py", True, False),
        ("tests/test_remi_server_app.py", True, False),
        ("tools/check_coverage.py", True, False),
        ("docs/remi-webui/api.md", True, False),
        ("docker/Dockerfile", True, False),
        ("README.md", True, False),
        ("CHANGELOG.md", True, False),
        ("pyrightconfig.json", True, False),
        (".github/workflows/release.yml", True, False),
        (".github/workflows/nightly.yml", True, False),
        (".github/workflows/windows.yml", True, False),
        ("webui.sh", True, False),
        ("webui-user.sh", True, False),
        ("webui.bat", True, False),
        ("webui-user.bat", True, False),
        ("extensions/Put Extensions here.txt", True, False),
        ("models/Stable-diffusion/Put Checkpoint here.txt", True, False),
        ("models/VAE/Put VAE here.txt", True, False),
        ("models/embeddings/Put Textual Inversion here.txt", True, False),
        # Cross-boundary files -> both python and webui
        ("remi/server/spa.py", True, True),
        ("remi/server/api_docs.py", True, True),
        ("localizations/zh_CN.json", True, True),
        ("extensions-builtin/sd_forge_controlnet/localizations/zh_CN.json", True, True),
        ("webui/src/api/openapi.json", True, True),
        ("webui/src/api/mock/contract/settings.json", True, True),
        ("webui/src/api/mock/contract/nested/schema.json", True, True),
        ("webui/src/api/mock/fixtures.ts", True, True),
        ("webui/src/api/app-options.ts", True, True),
        ("webui/src/features/model-bar/model-options.ts", True, True),
        ("webui/src/locales/zh-CN.json", True, True),
        ("webui/src/widgets/controlnet-unit/contract.json", True, True),
        ("webui/src/widgets/sigma-curve/schedule.fixture.json", True, True),
        ("webui/package.json", True, True),
        ("webui/pnpm-lock.yaml", True, True),
        ("webui/vite.config.ts", True, True),
        ("webui/tools/dump_schemas.py", True, True),
        ("webui/tools/nested/helper.py", True, True),
        ("webui/tools/shadcn-ui.LICENSE.txt", True, True),
        ("docs/remi-webui/frontend.md", True, True),
        ("tools/check.sh", True, True),
        ("tools/webui_python_pins.py", True, True),
        ("requirements.txt", True, True),
        ("requirements-dev.txt", True, True),
        (".github/workflows/check.yml", True, True),
    ],
)
def test_path_filters_route_frontend_backend_and_cross_boundary_files(rel_path: str, expect_python: bool, expect_webui: bool):
    filters = _parse_filters(_load_workflow())
    assert set(filters) == {"python", "webui"}
    assert _matches_any(filters["python"], rel_path) is expect_python, rel_path
    assert _matches_any(filters["webui"], rel_path) is expect_webui, rel_path


def test_upstream_crlf_manifest_and_webui_licenses_match_python_filter():
    filters = _parse_filters(_load_workflow())
    manifest = _read_upstream_crlf_manifest()
    assert manifest
    missed = [rel_path for rel_path in manifest if not _matches_any(filters["python"], rel_path)]
    assert not missed, f"upstream_crlf.txt entries missed by python filter: {missed}"

    licenses = sorted(f"webui/tools/{path.name}" for path in (ROOT / "webui" / "tools").glob("*.LICENSE.txt"))
    assert "webui/tools/shadcn-ui.LICENSE.txt" in licenses
    for rel_path in licenses:
        assert _matches_any(filters["python"], rel_path), rel_path
        assert _matches_any(filters["webui"], rel_path), rel_path


def test_check_workflow_uses_strict_mode_pinned_ty_and_gate_job():
    raw_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    workflow = _load_workflow()
    jobs = workflow["jobs"]

    assert "continue-on-error" not in raw_text
    assert "uvx ty" not in raw_text

    python_checks = next(step for step in jobs["python"]["steps"] if "tools/check.sh" in str(step.get("run", "")))
    assert "--strict" in str(python_checks["run"])
    assert "ty" in str(python_checks["run"])

    webui_checks = next(step for step in jobs["webui"]["steps"] if "tools/check.sh" in str(step.get("run", "")))
    assert "--strict" in str(webui_checks["run"])

    e2e_checks = next(step for step in jobs["webui-e2e"]["steps"] if "tools/check.sh" in str(step.get("run", "")))
    assert "--strict" in str(e2e_checks["run"])

    gate = jobs["gate"]
    assert gate["runs-on"] == "ubuntu-latest"
    assert set(gate["needs"]) == {"changes", "python", "webui", "webui-e2e"}
    assert "always()" in str(gate["if"])
    gate_env = gate["steps"][0]["env"]
    assert gate_env["WEBUI_E2E_RESULT"] == "${{ needs.webui-e2e.result }}"


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="gate step runs bash on ubuntu-latest")
@pytest.mark.parametrize(
    ("env_overrides", "expect_pass"),
    [
        # Expected passes and path skips
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "true", "CHANGES_WEBUI": "true", "PYTHON_RESULT": "success", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "success"}, True),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "true", "CHANGES_WEBUI": "false", "PYTHON_RESULT": "success", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "skipped"}, True),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "false", "CHANGES_WEBUI": "true", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "success"}, True),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "false", "CHANGES_WEBUI": "false", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "skipped"}, True),
        ({"EVENT_NAME": "workflow_dispatch", "INPUT_REF": "", "CHANGES_RESULT": "skipped", "CHANGES_PYTHON": "", "CHANGES_WEBUI": "", "PYTHON_RESULT": "success", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "success"}, True),
        ({"EVENT_NAME": "workflow_call", "INPUT_REF": "deadbeef", "CHANGES_RESULT": "skipped", "CHANGES_PYTHON": "", "CHANGES_WEBUI": "", "PYTHON_RESULT": "success", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "success"}, True),
        # Failures (including sharded webui-e2e failure)
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "true", "CHANGES_WEBUI": "false", "PYTHON_RESULT": "failure", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "false", "CHANGES_WEBUI": "true", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "failure", "WEBUI_E2E_RESULT": "success"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "false", "CHANGES_WEBUI": "true", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "failure"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "failure", "CHANGES_PYTHON": "", "CHANGES_WEBUI": "", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "skipped"}, False),
        # Cancellations
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "true", "CHANGES_WEBUI": "true", "PYTHON_RESULT": "cancelled", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "success"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "false", "CHANGES_WEBUI": "true", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "cancelled"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "cancelled", "CHANGES_PYTHON": "", "CHANGES_WEBUI": "", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "skipped"}, False),
        # Required jobs unexpectedly skipped
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "skipped", "CHANGES_PYTHON": "", "CHANGES_WEBUI": "", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "true", "CHANGES_WEBUI": "false", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "false", "CHANGES_WEBUI": "true", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "success"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "false", "CHANGES_WEBUI": "true", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "workflow_dispatch", "INPUT_REF": "", "CHANGES_RESULT": "skipped", "CHANGES_PYTHON": "", "CHANGES_WEBUI": "", "PYTHON_RESULT": "success", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "workflow_call", "INPUT_REF": "deadbeef", "CHANGES_RESULT": "skipped", "CHANGES_PYTHON": "", "CHANGES_WEBUI": "", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "success", "WEBUI_E2E_RESULT": "success"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "", "CHANGES_WEBUI": "false", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_PYTHON": "false", "CHANGES_WEBUI": "unknown", "PYTHON_RESULT": "skipped", "WEBUI_RESULT": "skipped", "WEBUI_E2E_RESULT": "skipped"}, False),
    ],
)
def test_check_gate_evaluates_outcomes(env_overrides: dict[str, str], expect_pass: bool):
    script = str(_load_workflow()["jobs"]["gate"]["steps"][0]["run"])
    proc = subprocess.run(["bash", "-euo", "pipefail", "-c", script], env=env_overrides, capture_output=True, text=True, check=False)
    assert (proc.returncode == 0) is expect_pass, f"env={env_overrides} rc={proc.returncode} stderr={proc.stderr!r}"


@pytest.mark.skipif(shutil.which("bash") is None or sys.platform == "win32", reason="gate step runs bash on ubuntu-latest")
@pytest.mark.parametrize(
    ("env_overrides", "expect_pass"),
    [
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_WINDOWS": "true", "WINDOWS_RESULT": "success"}, True),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_WINDOWS": "false", "WINDOWS_RESULT": "skipped"}, True),
        ({"EVENT_NAME": "workflow_dispatch", "INPUT_REF": "", "CHANGES_RESULT": "skipped", "CHANGES_WINDOWS": "", "WINDOWS_RESULT": "success"}, True),
        ({"EVENT_NAME": "workflow_call", "INPUT_REF": "deadbeef", "CHANGES_RESULT": "skipped", "CHANGES_WINDOWS": "", "WINDOWS_RESULT": "success"}, True),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_WINDOWS": "true", "WINDOWS_RESULT": "failure"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_WINDOWS": "true", "WINDOWS_RESULT": "cancelled"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "failure", "CHANGES_WINDOWS": "", "WINDOWS_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "skipped", "CHANGES_WINDOWS": "", "WINDOWS_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_WINDOWS": "true", "WINDOWS_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "workflow_dispatch", "INPUT_REF": "", "CHANGES_RESULT": "skipped", "CHANGES_WINDOWS": "", "WINDOWS_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "workflow_call", "INPUT_REF": "deadbeef", "CHANGES_RESULT": "skipped", "CHANGES_WINDOWS": "", "WINDOWS_RESULT": "skipped"}, False),
        ({"EVENT_NAME": "pull_request", "INPUT_REF": "", "CHANGES_RESULT": "success", "CHANGES_WINDOWS": "", "WINDOWS_RESULT": "skipped"}, False),
    ],
)
def test_windows_gate_evaluates_outcomes(env_overrides: dict[str, str], expect_pass: bool):
    windows_path = ROOT / ".github" / "workflows" / "windows.yml"
    script = str(yaml.safe_load(windows_path.read_text(encoding="utf-8"))["jobs"]["gate"]["steps"][0]["run"])
    proc = subprocess.run(["bash", "-euo", "pipefail", "-c", script], env=env_overrides, capture_output=True, text=True, check=False)
    assert (proc.returncode == 0) is expect_pass, f"env={env_overrides} rc={proc.returncode} stderr={proc.stderr!r}"


def test_windows_workflow_uses_internal_path_filter_and_gate_job():
    windows_path = ROOT / ".github" / "workflows" / "windows.yml"
    raw_text = windows_path.read_text(encoding="utf-8")
    workflow = yaml.safe_load(raw_text)
    triggers = _triggers(workflow)

    assert "paths" not in (triggers.get("push") or {})
    assert "paths" not in (triggers.get("pull_request") or {})
    assert workflow["permissions"] == {"contents": "read", "pull-requests": "read"}

    uses = re.findall(r"uses: (\S+)", raw_text)
    assert any(use == "dorny/paths-filter@ceb8a2b8f2d89434be7ff52d3de7ec3738c5cc9d" for use in uses), uses

    jobs = workflow["jobs"]
    assert "!inputs.ref" in str(jobs["changes"]["if"])
    assert "workflow_dispatch" in str(jobs["changes"]["if"])
    assert jobs["windows"]["needs"] == "changes"
    assert "needs.changes.outputs.windows == 'true'" in str(jobs["windows"]["if"])

    gate = jobs["gate"]
    assert gate["runs-on"] == "ubuntu-latest"
    assert set(gate["needs"]) == {"changes", "windows"}
    assert "always()" in str(gate["if"])
