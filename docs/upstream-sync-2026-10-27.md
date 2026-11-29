# Upstream Sync — 2026-10-27

Git merge of Forge Neo `neo` at [`c6c2b43d`](https://github.com/Haoming02/sd-webui-forge-classic/commit/c6c2b43d03580160db7acb3c3bc22284a1e097e6) (26 commits since `46af880c`, [2026-10-14](upstream-sync-2026-10-14.md)). First sync following [upstream-absorption.md](remi-webui/upstream-absorption.md): runtime merged in `78f325d3`, Gradio UI changes translated to `params()`, settings widgets, and SPA code.

## User-Facing Changes

- **Moss-Image & Moss-Image-Edit**: New OpenMOSS family, `Moss` UI preset, Skip Layer Guidance (SLG), and standalone **JSON Builder** page.
- **Extras -> DeGrid**: Now off by default (`"degrid": {"degrid_enabled": true}` via API).
- **Dimensions**: txt2img Width/Height max raised to **4096** (img2img stays 2048).
- **Runtime & deps**: `torch 2.14.0+cu130` / `torchvision 0.29.0` (Nunchaku pair removed), `Pillow 13.0.0`, `comfy-kitchen 0.2.40`, `accelerate 1.15.0`, `GitPython 3.1.62`, `pillow-heif 1.8.1`, `tqdm 4.70.1`; Forge Neo `2.31`.
- **Removed flag**: `--onnxruntime-gpu` removed upstream (fails argparse if passed).

## Commit Classification

| Category | Upstream commits / files | Remi integration |
| --- | --- | --- |
| **Runtime (merged)** | `be6fa5d4`, `c6c2b43d`, `a83c1c82`, `0c388f8b` | Moss-Image / Edit engines, Qwen3.5-9B encoder, `PresetArch.moss`, `moss_do_reference`, `modules/processing_scripts/slg.py`, Moss LoRA `qkv` split. |
| **Runtime (merged)** | `e78e1453`, `9d274922`, `e279f808`, `f7f23149`, `796c65f7`, `2c24de16`, `ad607938`, `d880e8b8`, `6b3a78d7`, `327b7f89`, `10bb5ed9` | VAE PyTorch attention (AMD enabled), no fp16 linear fast path on GGUF, mixed-precision memory/logging, no low-bit compute on CPU, `alpha_threshold` (default 16), VAE override via `forge_additional_modules`, `comfy-kitchen 0.2.40`. |
| **UI translated** | `be6fa5d4` (`sd_forge_json_builder`), `3a0e725a` (`degrid.py`), `04772d93` (`image_stitch.py`), `93950eb8` (`presets.py`), `2c24de16`, `f74f60c5`, `c6c2b43d` | Gradio-free `json-builder` SPA page ([ports/json-builder.md](remi-webui/ports/json-builder.md)); txt2img 4096 max; DeGrid closed/off by default; ImageStitch edit-model list; `ui.Choice(allow_custom=True)` presets; new settings (`alpha_threshold`, `slg_*`, `moss_do_reference`, `xyz_use_cost`) + zh-CN; `prompt_box_style` skipped. |
| **Adapted** | `sd_forge_spectrum/` (`34022261`) | Kept Remi's Spectrum fork; ported skipped-uncond support (`test_skipped_uncond.py`) and added `_replaced_blocks` branch signature for SLG compatibility ([remi-architecture-notes.md](remi-architecture-notes.md#seams)). |
| **Adapted** | `launch_utils.py`, `initialize.py`/`errors.py`, `script_callbacks.py`, `xyz_grid.py`, `requirements.txt`, `README*.md` | Updated torch 2.14.0+cu130 + Docker/tests; delegated `initialize.check_versions()` to `errors.check_versions()`; merged `caller_filename()`; merged XYZ cost system (`xyz_use_cost`) + VAE axes while keeping Remi `params()`; kept Remi READMEs with Moss-Image additions. |
| **Skipped** | `acc2e876` (`modules/ui.py`), `a552980e` (`ui_extra_networks_checkpoints_user_metadata.py`) | Deleted Gradio files; Remi refreshes models in `remi/server/runtime.py` and uses `remi/networks.py` metadata fields. |

## Validation

- **`tools/check.sh`** (Python 3.13, torch 2.14.1, Pillow 13.0.0, Apple M4): all 59 steps passed, including Gradio ban (`TID251`), 80 CRLF files, `/sdapi/v1` contract (`LAST_ABSORBED = c6c2b43d`), i18n, vitest, and Playwright e2e.
- **Real-model smoke** (`tools/smoke_real.py --features --models`, Apple M4, Anima Turbo v1.1, [docs/research/smoke/2026-10-27.json](research/smoke/2026-10-27.json)): 103/103 passed; txt2img pixel-identical (mean 0, max 0), infotext diff `neo-2.30 -> neo-2.31`, zero Gradio loaded.
- **Pending GPU**: Moss-Image / Edit generation, SLG + Spectrum on Moss-Image, and XYZ VAE axes.
