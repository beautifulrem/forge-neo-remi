# Anima Artist Scheduled Mixer

English | [中文](README_zh.md)

Built-in Forge Neo Remi extension for Anima artist tag mixing closer to SDXL-style artist chains (available in txt2img and img2img). Each artist row is encoded independently and blended inside Anima cross-attention during sampling, following [An1X3R/Anima-Artist-Mixer](https://github.com/An1X3R/Anima-Artist-Mixer) and **汐浮尘/utowo** instead of packing multiple artists into one LLM prompt.

## Features

- **Per-artist rows**: independent artist prompt, weight (combined with inline multipliers like `(wlop:1.2)`, `[wlop:0.8]`, `wlop:1.2`), block range, Start/End step fraction, peak, curve, and stage preset.
- **Prompt editing & Hires. fix**: resolves `[a:b:N]` and `[a|b]` per step in every artist branch; supports independent Hires. fix rows or disabling mixing during Hires. fix.
- **Blending & presets**: `Output average + Interpolate` default (with `Quality-safe delta` for conservative blends), `Performance` / `Balance` (default) / `Quality` optimization presets, and text-encoding cache.
- **State & templates**: auto-saves tab state in the browser's page draft (no settings file is written) and saves templates to `<data>/extension-data/anima-artist-scheduled-mixer/artist_mixer_templates.json` using language-independent internal values. **Reset all to defaults** clears tab state without deleting templates.
- **Localization**: follows the WebUI's active language (`localizations/zh_CN.json`).

## Row Controls & Defaults

- Put one artist per row for predictable scheduling (comma-separated chains still work).
- **Blocks**: written in the 28-block (2B) layout. On 2.9B (40-block) and 3.8B (52-block) models, each 2B index also selects its inserted copies (`10-18` → `15-27` on 2.9B, `20-36` on 3.8B). Indices past 27 are ignored (`0-51` selects all blocks); empty uses the preset default (`0-51` for Balance/Quality, `10-18` for Performance); invalid-only ranges skip that row with a console warning.
- **Stage + Shift + Auto Shift**: Composition (early), Character (middle), Style (from the first steps to the end; the stage scheduler's style window, see its README). Picking a non-Custom stage updates Start/End/Peak immediately; turn off Auto Shift to fine-tune manually.
- **Recommended defaults**: `Balance`, `Output average`, `Interpolate`, global strength `0.70`, default blocks `0-51` (`10-18` for Performance).

## Infotext & API

- **Infotext**: writes JSON internal values alongside the `Anima Artist Mixer` summary: `Anima Artist Mixer options`, `Anima Artist Mixer base` (`[artist, weight, blocks, start, end, peak, curve, stage, auto_shift]`), and `Anima Artist Mixer hires` (when Hires mixes independently). Pasting restores the panel across EN/ZH UIs without modifying templates or the cache toggle.
- **API (`alwayson_scripts`)**: 15 slots in panel order — `enable`, `hires_independent`, `disable_hires_mixing`, `global_strength`, `optimization`, `combine_mode`, `fusion_mode`, `apply_uncond`, `enable_cache`, `base_rows`, `hires_rows`, plus optional template slots (`template`, `template_target`, `template_name`, `rename_to`, ignored during runs). Row entries accept dicts or lists in field order; a row without a curve holds, as a new panel row does (Smooth starts from zero: a Style row on Smooth kept 0.09 of wlop's look on Anima 2B, on Hold all of it); Shift comes from `distilled_cfg_scale` / `hr_distilled_cfg`. Legacy 653-arg Gradio payloads are rejected.

## Settings of the old extension

### Not carried over

Checked by `tests/test_remi_extension_settings.py`:

| Setting | Why |
|---|---|
| `anima_artist_scheduled_mixer_language` | The panel's own language radio (`zh` / `en`, default `zh`, applied on Reload UI), which also opened the English / 中文 switch above the panel's description in that language. The panel now follows the WebUI's language like every other panel: pick English or 简体中文 in the header (Appearance → Language), which switches without a reload; the setting *Language* (`localization`) is the default for browsers that have not picked one. The description and every option label are translated with it (`localizations/zh_CN.json`), so the separate description switch is gone too. Templates and infotext store internal values, so they apply and paste between the two languages. |

## Notes & License

- `AND` composable prompts are unsupported: mixing is skipped for that pass and infotext records `Anima Artist Mixer: disabled: AND prompts are not supported`.
- Cross-attention forwards are overridden per model call and always restored (including on errors); model weights and text-encoder layers are never modified.
- It cannot be perfectly lossless like SDXL artist mixing, because Anima uses a non-linear LLM text encoder; the goal is controlled style blending with less interference between artist tags.
- License: see [LICENSE](LICENSE) and [LICENSE_zh.md](LICENSE_zh.md).
