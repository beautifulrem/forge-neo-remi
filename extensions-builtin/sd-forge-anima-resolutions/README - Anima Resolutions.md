# Anima Resolutions

Built-in Forge Neo Remi extension for [Anima](https://huggingface.co/circlestone-labs/Anima) providing curated resolution pickers, img2img aspect-preserving upscaling targets, size randomization, and session prompt history.

## Features

- **Resolution presets (txt2img)**: searchable standard and high-res preset lists showing megapixels and aspect ratio; selecting a preset sets Width and Height together.
- **Randomize toggles (txt2img)**: roll each job's dimensions from the standard pool, the high-res pool, or their union (img2img is unaffected).
- **img2img size fit**: when **Fit the size to each new source image** is enabled (or on **Fit now**), computes a multiple-of-64 `Resize to` target from the source image's `Size` infotext (fallback: pixel dimensions).
- **Session prompt history**: 100-entry server-side ring buffer of recent txt2img positive prompts (deduplicated, newest first, cleared on WebUI exit) with one-click restore and **Refresh**.

## Preset Pools & img2img Fit Rules

| Pool / Target | Multiple | Side bounds | `W + H` window | Ordering |
|---|---|---|---|---|
| Standard (`RESOLUTIONS`, ~120 entries) | 64 px | `640–1536` | `≤ 2176` | Grouped by orientation, sorted by aspect ratio |
| High-res (`HIGH_RES_RESOLUTIONS`, 135 entries) | 64 px | `704–1856` | `2560–3072` | Largest total pixels first |
| img2img fit (`upscale_target`) | 64 px | `≤ 1856` | `2560–3072` | Highest `W + H` within `MAX_UPSCALE_DRIFT` (3%), tie-break by least drift |

- Standard presets naturally include standard SDXL ~1 MP buckets (`1024²`, `1152×896`, `1216×832`, `1344×768`, `1536×640`) plus Anima-tuned pairs.
- img2img fit never downscales (`target W ≥ source W`, `target H ≥ source H`), falls back to the least-drift candidate for extreme aspect ratios, and nudges in-window sources up toward `3072` unless already at the within-cap max. Use the **Resize to** tab in img2img for the written Width/Height to take effect.

## Architecture

- Panel params in `scripts/anima_resolutions.py` (`before_process` handles Randomize toggles and prompt history; `use_history` / `refresh_history` / `fit_to_source` / `fit_to_source_now` actions).
- Frontend widgets: `webui/src/widgets/resolution-presets` (txt2img) and `webui/src/widgets/source-size-fit` (img2img).
- Localization: `localizations/zh_CN.json` and each widget's `locales/zh-CN.json`. Tests and Gradio parity fixtures live in `tests/`.
