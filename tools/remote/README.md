# Remi Remote Validation Harness (`tools/remote/`)

Ephemeral Modal (`1.6.4`) validation runner for cross-platform Linux CPU and CUDA verification.

## Guardrails

- **Zero runtime coupling**: `remi/` and `backend/` never import `modal`; all Modal code stays in `tools/remote/`.
- **Ephemeral only (`modal run`)**: Never `modal deploy`. Functions enforce `scaledown_window=30`, `timeout=600`, `retries=0`, `region=None`, and App tag `{"project": "remi-remote-validation"}`.
- **Filtered zero-rebuild snapshot**: `Image.add_local_dir(..., copy=False, ignore=FilePatternMatcher(...))` excludes `.git`, `.venv`, `venv`, `webui/node_modules`, `webui/dist`, `.env*`, `models/`, `outputs/`, `remi-data/`, `logs/`, `*.safetensors`, `*.ckpt`, `*.gguf`, and `.agents/`.
- **Isolated HF cache volume**: `remi-hf-cache` (v2, mounted at `/cache/hf`, `HF_HUB_CACHE=/cache/hf`) is writable only during `--tier prefetch` (selective `hf_hub_download`, never `snapshot_download`) and `read_only=True` on CUDA runs.
- **Spend cap (`<= $30 USD`)**: Local estimator enforces `$20` soft / `$30` hard stops alongside `modal.billing.workspace_billing_report(...)` (fallback: `modal billing report` CLI).

## Tiers

| Tier / Flags | Purpose |
| --- | --- |
| `--dry-run` (local, free) | Validates arguments, snapshot ignore rules, and cost estimate without calling Modal |
| `--tier cpu` | Gradio-free check, Linux CPU pytest subset, `/sdapi/v1` contract, `upstream_forks.py budget`, `check_line_endings.py`, CPU synthetic benchmark |
| `--tier prefetch` | Selectively downloads one `circlestone-labs/Anima` checkpoint + `qwen_3_06b_base.safetensors` + `qwen_image_vae.safetensors` into `remi-hf-cache` |
| `--tier cuda --subrun <name> --gpu L4` | CUDA verification (`anima`, `extensions`, `families`, `bench`, or `all`) on `L4` (`$0.000222/s`) |
| `--tier billing` | Queries current Modal workspace spend and verifies cap status |

## Commands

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
