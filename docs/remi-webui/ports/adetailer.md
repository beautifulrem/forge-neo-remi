# Port: ADetailer-Neo

Ported 2026-10-15: `lib_adetailer/ui.py` converted from `ui()` to `params()` with unchanged processing and zero Gradio imports. Snapshot at `extensions-builtin/ADetailer-Neo/tests/fixtures/legacy_ui_<tab>.json`; full parity, schema, paste, refresh, settings, X/Y/Z, route, and zh-CN tests live in `extensions-builtin/ADetailer-Neo/tests/test_adetailer_params.py` (using stub detector names so an empty `models/adetailer` passes).

## Arguments & UI Behavior

- **Positional layout (`param_order`)**: `ad_enable`, `ad_skip_img2img`, each tab's `ALL_ARGS` (`ad_model`, …, `ad_model_2nd`, …), then trailing UI-only `ad_model_is_world<suffix>` flags ([UI-only params come last](scripts-postprocess-detail-daemon.md#ui-only-params-come-last)). `pack_args` converts scalar args into legacy `[enable, skip, dict…]` and passes existing `/sdapi` dict lists through untouched.
- **`/sdapi/v1/script-info`**: Reports `2 + 40 × tabs` scalar args rather than `[enable, skip, dict…]`.
- **YOLO-World & refresh**: `ad_model_changed` and **Refresh models** set `ad_model_is_world<suffix>` from `"-world" in model` without rebuilding UI; refresh atomically swaps the detector map without downloading.
- **Infotext paste**: Any `ADetailer model*` key enables ADetailer and activates only the tabs present in the pasted text.

## Lazy Detector Downloads

- Startup scanning uses `get_models(..., download=False)` (`lib_adetailer/detection/common.py`) so fresh data directories never block startup on network downloads; missing stock detectors still appear in the dropdown and download lazily on first use (`AfterDetailerScript.get_ad_model`).
- `--ad-no-huggingface` (`preload.py`) disables lazy downloads, lists only local files, and fails clearly if a unit requests a missing stock detector. Covered by `test_adetailer_params.py` and offline startup tests in `tests/test_remi_server_runtime.py`.

## Known Core Limitation

- Reusing a queued `/sdapi` job whose ADetailer arguments are dicts populates raw dicts into form fields (`args_to_values`), failing form validation. Needs a core script hook to unpack raw processing args back into `ad_*<suffix>` form values.
