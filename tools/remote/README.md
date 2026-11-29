# Remi Remote Validation Harness (`tools/remote/`)

Ephemeral [Modal](https://modal.com/) validation runner (the `modal` client is not a project dependency: install it yourself) for cross-platform Linux CPU and CUDA verification.

## Guardrails

- **Zero runtime coupling**: `remi/` and `backend/` never import `modal`; all Modal code stays in `tools/remote/`.
- **Ephemeral only (`modal run`)**: Never `modal deploy`. Functions enforce `scaledown_window=30`, `timeout=600`, `retries=0`, `region=None`, and App tag `{"project": "remi-remote-validation"}`.
- **Filtered zero-rebuild snapshot**: `Image.add_local_dir(..., copy=False, ignore=FilePatternMatcher(...))` excludes `.git`, virtualenvs, `webui/node_modules`, `webui/dist`, secrets (`.env*`, `*.pem`, `*.key`), user data (`models/`, `output(s)/`, `remi-data/`, `extensions/`, `config.json`, databases, logs, caches) and weight files (`*.safetensors`, `*.ckpt`, `*.gguf`, `*.pt`, …); the full list is `IGNORE_PATTERNS` in `modal_validate.py`.
- **Isolated HF cache volume**: `remi-hf-cache` (v2, mounted at `/cache/hf`, `HF_HUB_CACHE=/cache/hf`) is writable only during `--tier prefetch` (selective `hf_hub_download`, never `snapshot_download`) and `read_only=True` on CUDA runs.
- **Spend cap (`<= $30 USD`)**: Local estimator enforces `$20` soft / `$30` hard stops alongside `modal.billing.workspace_billing_report(...)` (fallback: `modal billing report` CLI).

## Tiers

| Tier / Flags | Purpose |
| --- | --- |
| `--dry-run` (local, free) | Validates arguments, snapshot ignore rules, and cost estimate without calling Modal |
| `--tier cpu` | Gradio-free check, Linux CPU pytest subset, `upstream_forks.py budget`, a CRLF check of the snapshot, CPU synthetic benchmark. The snapshot has no `.git`, so the `/sdapi/v1` contract is reported `SKIPPED` and `check_line_endings.py` is replaced by the snapshot check |
| `--tier prefetch` | Selectively downloads one `circlestone-labs/Anima` checkpoint + `qwen_3_06b_base.safetensors` + `qwen_image_vae.safetensors` into `remi-hf-cache` |
| `--tier cuda --subrun <name> --gpu <type>` | CUDA verification (`anima`, `extensions`, `families`, `bench`, or `all`) on `T4`, `L4` (default, `$0.000222/s`), `A10G`, or `L40S` |
| `--tier billing` | Queries current Modal workspace spend and verifies cap status |

## Commands

Commands use `.venv/bin/python`; substitute `venv/bin/python` if you installed with `webui.sh` (its default `VENV_DIR`).

```bash
# Local dry-runs (free)
.venv/bin/python tools/remote/modal_validate.py --tier cpu --dry-run
.venv/bin/python tools/remote/modal_validate.py --tier cuda --subrun all --gpu L4 --dry-run

# Remote CPU, weight prefetch, and CUDA L4 runs
modal run tools/remote/modal_validate.py --tier cpu --report-out /tmp/modal_cpu.json
modal run tools/remote/modal_validate.py --tier prefetch
modal run tools/remote/modal_validate.py --tier cuda --subrun anima --gpu L4   # or extensions | families | bench

# Billing & post-run cleanup check
.venv/bin/python tools/remote/modal_validate.py --tier billing
modal app list && modal volume ls remi-hf-cache
```
