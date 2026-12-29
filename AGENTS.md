# AGENTS.md — Forge Neo Remi

Instructions for coding agents and contributors working in `beautifulrem/forge-neo-remi` (default branch: `remi`).

## Toolchain & Quality Gates

All automated Python and frontend gates live in `tools/check.sh`. CI (`.github/workflows/check.yml`) runs the exact same commands with `--strict` using pinned tool versions from `requirements-dev.txt` (`ruff`, `ty`, `pytest`).

### Common Commands

```sh
# List every quality-gate step
tools/check.sh --list

# Fast Python lint, format, and typecheck gate (runs env:gradio-free, ruff:*, ty:remote, ty:remi)
tools/check.sh --only env,ruff,ty --strict

# Format Remi-owned Python files (line-length = 1024 from pyproject.toml)
python -m ruff format remi tools webui/tools docs tests/remi_*.py tests/test_remi_*.py modules/extra_networks_pages.py modules/redact.py

# Run Python unit/contract tests alongside lint and typecheck
tools/check.sh --only env,ruff,ty,pytest,contract,i18n:server --strict

# Run the SPA build, lint, and unit gates (and Playwright E2E separately)
tools/check.sh --only pnpm,i18n:spa,api-docs,perf --strict
tools/check.sh --only e2e --strict

# Run the full suite locally
tools/check.sh
```

Set `PYTHON=/path/to/gradio-free/python` if `tools/check.sh` does not auto-detect your virtual environment.

## Guardrails

- **Gradio-free Python:** Never import or add `gradio`, `gradio_client`, or `gradio_rangeslider` to `requirements.txt` or `requirements-dev.txt` (enforced by `env:gradio-free` and Ruff `TID251`).
- **Pinned `ty` and `ruff`:** Keep `ruff` and `ty` pinned with exact `==` versions in `requirements-dev.txt`. Do not add global `ty` suppressions or `continue-on-error: true` in CI.
- **Formatting scope & CRLF preservation:** `ruff:format` checks Remi-owned Python paths only. Never reformat upstream Forge Neo shared-origin files listed in `tools/upstream_crlf.txt` (`contract:line-endings` enforces CRLF on those files; run `python tools/check_line_endings.py --fix` if needed).
- **Workflows & release invariants:** Edits to `CHANGELOG.md` or `.github/workflows/*.yml` are validated by `tests/test_remi_release.py` and `tests/test_remi_check_workflow.py`. Keep `contents: read` on non-publishing jobs and pin GitHub Actions to full 40-char commit SHAs.
- **Further reading:** See `CONTRIBUTING.md` and `docs/remi-webui/testing.md`.
