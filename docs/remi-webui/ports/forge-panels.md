# Ports: Forge Panels

Covers `compile`, `MultiDiffusion`, `Never OOM`, `PiD`, `Radial`, `Sparse`, `Spectrum`, `NegPiP`, `LoRA schedule`, and `comments` (ported 2026-10-15). Each `ui()` became `params()` with unchanged processing and zero Gradio imports. Snapshots live at `extensions-builtin/<ext>/tests/fixtures/legacy_ui_<tab>.json` and are checked via `tests/remi_port_harness.py` (`assert_matches_snapshot`).

## Argument & Runtime Differences

- **Spectrum**: Appends trailing 16th UI-only param `preset_name` ([UI-only params come last](scripts-postprocess-detail-daemon.md#ui-only-params-come-last)). Processing ignores it; `script_arguments` pads legacy 15-arg lists and rejects >16.
- **Sparse Attention**: `percent` stays a single `[low, high]` `ui.RangeSlider`. Fast fused Comfy Kitchen Sol-Attn kernels require NVIDIA sm_80+ or ROCm matrix cores (noted in panel). On MPS/CPU/older GPUs, Remi runs deterministic head-chunked `reference_sol_attn` (`_deterministic_sol_attn`), replacing non-deterministic `scatter_add_` with fixed-order block sums (fixing MPS parity drift observed at mean 9.9 / max 237) and emitting a slow-path job warning; OOM falls back to dense attention. Covered by `tests/test_sparse_attention.py`.
- **PiD**: Switch uses `exclusive=("pid_hires", "pid")` on txt2img (replaces `wire_exclusive_components`).
- **NegPiP & LoRA schedule**: No UI (`ui()` absent); runner provides empty layouts.

## UI & Localization Notes

- **MultiDiffusion**: `detect_size` ("Use source image size") reads img2img `init_img` dimensions from the server upload index and clamps to slider bounds without 64 px snapping.
- **Spectrum presets**: Apply coerces stored `presets.json` values through layout validation (toast on invalid entries); Save/Delete hold a file lock; Delete uses `danger` variant.
- **Localization**: Extension zh-CN catalogs merge flat with core and `sd-webui-language-diffusion`; identical English keys must match core translations (`tests/test_remi_port_forge_panels.py`). Unparameterized toast strings are pre-populated for future toast i18n.
