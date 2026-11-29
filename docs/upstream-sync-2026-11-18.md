# Upstream Sync — 2026-11-18

Git merge of Forge Neo `neo` at [`89e2e09d`](https://github.com/Haoming02/sd-webui-forge-classic/commit/89e2e09d38b56c4f15558f06ee3773045e44f97e) (51 commits since `c6c2b43d`, [2026-10-27](upstream-sync-2026-10-27.md)), following [upstream-absorption.md](remi-webui/upstream-absorption.md). No upstream commits touched Remi forks (`tools/upstream_forks.py review`).

## User-Facing Changes

- **GGUF restored**: Replaced vendored `modules_forge/packages/gguf` with `gguf==0.19.0` and Triton K-quant dequantizer (`kquant_triton.py`).
- **Anima RGBA**: Transparent image output with [Anima-RGBA LoRA/VAE](https://huggingface.co/localai0301/Anima-RGBA); set `img2img_background_color` to `(255, 255, 255)` for transparent img2img.
- **Unified reference resizing**: `reference_max_side` (default `1024`, `0` = no limit) replaces ImageStitch's "Maximum Side Length" slider and `qwen_vae_resize` (legacy 3rd API arg ignored).
- **Checkpoint preferred modules**: Checkpoint metadata supports `vae_te` (Preferred VAE / text encoders), auto-applied when clicking a checkpoint card.
- **Extension index & CLI**: **Extensions -> Available** defaults to the third-party [Forge Neo index](https://github.com/eduardoabreu81/forge-neo-extensions) with a `2025+` filter; added `--disable-preset`, `--sort-preset`, `--force-w4a8`, and `docker/Dockerfile.rocm`; removed `--directml`.
- **Deps & CodeFormer**: `GitPython 3.2.1`, `comfy-kitchen 0.2.41`, `protobuf 6.33.6`, Forge Neo `2.32`; `spandrel_extra_arches` removed from `requirements.txt` (install manually for CodeFormer).

## Commit Classification

| Category | Upstream commits / files | Remi integration |
| --- | --- | --- |
| **Runtime (merged)** | `ed74b625`, `57c7977f`, `c30f02e0`, `be910116`, `865255e6`, `753a40d7`, `398279fe`, `49bc706b`, `2d79fc2f` | AMD gfx11 fp8 guard, CUDA 13 check; Moss/mixed/Wan VAE (`_wan_cache.py`)/Krea speedups; unequal-length cond/uncond batching. |
| **Runtime (merged)** | `b72495f7`, `60479cb1`, `fa5ffcd5`, `9653c15b`, `14223a4b`, `b59500ed`, `96e8fec2`, `51c0b26a`, `4f4284b0`, `10d7bc5e`, `6017d53d`, `caaa2cca` | Ops fallbacks, `--force-w4a8`, nvfp4/GGUF pinning, `get_attn_precision` fix, Qwen vision device, Anima RGBA backend, `gguf` loader, `resize_reference`. |
| **Runtime (merged)** | `42c1a92f`, `936d9dac`, `980cd471`, `7d6fd36c`, `1b5c396b`, `79b4104c`, `197bb4ff`, `dc86121b`, `a31a8ba0`, `8406f5d0`, `11a5f14c`, `89e2e09d`, `308fa6f9`, `d4a4265f`, `2c25fd9c` | Natural sorting at source; XYZ `Prompt S/R (LoRA)` and `Text Encoder` axes + `disable_log`; removed `--directml`/`EnumAction`; `torch.accelerator` check; unreadable checkpoint skip; `neo-2.32`. |
| **UI translated** | `caaa2cca`, `507e66fb`, `1f2f068d`, `6a8cbc01`, `e67193d9`, `7f00fbb4`, `fc69a4f7`, `2900d594` | ImageStitch drops slider; `reference_max_side` setting; `vae_te` preferred modules in `EditMetadataDialog.tsx` + `selectCheckpoint()` (kept Remi's `sd version` over `sd_arch`); `Slider.tsx` snaps typed integers to step; `DEFAULT_INDEX_URL` + `2025+` filter; `--disable-preset`/`--sort-preset` in `ui_preset_choices()`; failed-LoRA cache + reasons in job warnings; `docker/Dockerfile.rocm` (`TORCH_INDEX=rocm7.2`). |
| **Adapted** | `backend/nn/anima.py`, `diffusion_engine/anima.py`, `main_entry.py`, `presets.py`, `pyproject.toml`, `README*.md`, `lib_negpip/anima.py`, `legacy_ui_recordings.py` | Added `fit_reference` for Anima frame-stacked references (`test_anima_reference_size.py`); kept Anima online-LoRA hook and Remi ruff config; updated FreeFuse tests for `gguf` package; re-recorded ImageStitch legacy fixtures from `89e2e09d`; restored CRLF on `refiner.py`, `sysinfo.py`, `xyz_grid.py`. |
| **Skipped** | `939a6473`, `99550df2`, `e67193d9` (CPU threads), `1f2f068d` (`sd_arch`) | Deleted Gradio CSS; Remi uses server job workers for extension updates and keeps `sd version`. |

## Validation

- **`PYTHON=venv/bin/python tools/check.sh --strict`** (macOS Apple Silicon): 59/59 passed (pytest, contracts, CRLF, i18n, SPA build/lint/vitest, Playwright e2e incl. Anima ImageStitch, legacy Gradio recorder). Pyright findings on changed lines fixed in follow-up.
- **Pending GPU**: GGUF checkpoint, Anima RGBA, Edit model resizing at `reference_max_side`, non-1024 Anima Edit img2img, and ROCm Docker image on AMD hardware.
