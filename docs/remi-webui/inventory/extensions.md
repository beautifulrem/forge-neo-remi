# Inventory: Built-in Extensions & Bundled Scripts

Historical audit of all 50 `extensions-builtin/` directories (49 at initial audit + row 50 `sd_forge_json_builder`), 7 `scripts/`, and 7 `modules/processing_scripts/` prior to the Gradio-free rewrite.

- **Footprint**: 67,988 Python LOC (182,960 incl. vendored `forge_legacy_preprocessors`), 78 JS/TS/Vue files (2.77 MB; 75% in `agent-scheduler` 1.33 MB and PAIO 0.71 MB), 58 CSS files (1.17 MB), **113 custom HTTP routes**, 105 extension settings (`tests/fixtures/legacy_ui/extension_settings.json`), 17 extensions with tests (68 test files).
- **Adaptation classes**: **Class 1** (32, Python-only or standard UI), **Class 2** (13 + JSON Builder, needed one native widget/feature or small JS replacement), **Class 3** (4: `agent-scheduler`, `sd-webui-prompt-all-in-one-neo`, `sd-webui-tagcomplete-neo`, `sd_forge_controlnet` — full SPA rewrite).

## 1. Built-in Extensions (50)

Entry key: `S-AO`/`S-sel` = Script `ui()`, `T` = `on_ui_tabs`, `Set N` = settings, `AC` = `after_component`, `XN` = extra networks, `API` = routes, `BUI` = `before_ui`.

| # | Extension | UI entry | Blocks/fns (tab) | JS / Routes / Special | Class & status |
| --- | --- | --- | --- | --- | --- |
| 1 | `ADetailer-Neo` | S-AO, Set 12, AC, BUI, API | ~265 / ~170 | 3 routes; RangeSlider, `State(callable)` | **2** ([ports/adetailer.md](../ports/adetailer.md)) |
| 2 | `agent-scheduler` | S-AO, T, Set 9, AC, API | 36+3 / ~14 | 1.33 MB JS (AG Grid), 34 routes, post-launch `Blocks` | **3** (native SPA queue) |
| 3 | `anima-artist-scheduled-mixer` | S-AO, Set 1, AC | 828 / 147 | `gr.on` (~660 triggers), 32×10×2 rows | **1** (perf hotspot) |
| 4 | `anima-lora-layer-weight` | S-AO, Set 1 | 50 / 3 | Tabs/TabItem | **1** |
| 5 | `anima-lora-stage-scheduler` | S-AO, Set 1 | 102 / 20 | `_js` clipboard, `.release/.input` | **1** |
| 6 | `extra-options-section` | S-AO, Set 4 | 1+N / 1 | Nested `gr.Blocks` + `.load` | **1** |
| 7–10 | `forge_legacy_preprocessors`, `forge_preprocessor_{inpaint,reference,tile}` | none | 0 / 0 | 42+ ControlNet preprocessors (115k LOC vendored) | **1** (via CN) |
| 11 | `mobile` | JS only | 0 / 0 | `mobile.js` 1.2 KB | **Deleted** ([ports/scripts-postprocess-detail-daemon.md](../ports/scripts-postprocess-detail-daemon.md#deleted-mobile-prompt-bracket-checker)) |
| 12 | `prompt-bracket-checker` | JS only | 0 / 0 | `prompt-bracket-checker.js` 2.7 KB | **Deleted** ([ports/scripts-postprocess-detail-daemon.md](../ports/scripts-postprocess-detail-daemon.md#deleted-mobile-prompt-bracket-checker)) |
| 13 | `repeat-generate-4NEO` | JS only | 0 / 0 | 19 KB JS; posted directly to `./queue/join` | **2** (native repeat) |
| 14 | `sd-forge-anima-prompt-rescale` | S-AO | 20 / 1 | Standard controls | **1** |
| 15 | `sd-forge-anima-resolutions` | S-AO (t2i), AC | ~12 / ~6 | 10 tracked IDs, foreign Generate/Send-to hooks | **1** |
| 16 | `sd-forge-dynamic-shift` | S-AO, AC, BUI | 19 / 5 | InputAccordion, XYZ axes | **1** |
| 17 | `sd-forge-negpip` | S-AO (no UI) | 0 / 0 | `on_cfg_denoiser` | **1** |
| 18 | `sd-forge-prompt-blacklist` | S-AO, AC | 12 / 2 | Writes foreign prompt textbox | **1** |
| 19 | `sd-forge-prompt-workshop` | T | ~74 / 13 | 14.5 KB JS, 7 `State`, Booru grabber, JC handoff | **2** (ported `#/ext/prompt-workshop`) |
| 20 | `sd-lock-img2img-steps` | S-AO (i2i) | 2 / 0 | 5 KB JS guarding steps on paste | **2** |
| 21 | `sd-postprocess-suite` | S-AO, AC | 322 / 31 | 27 stages, ColorPicker, `.cube` File, `pp_send.js` | **1** ([ports/scripts-postprocess-detail-daemon.md](../ports/scripts-postprocess-detail-daemon.md)) |
| 22 | `sd-webui-detail-daemon` | S-AO, Set 2 | 229 / 109 | 12 matplotlib `gr.Plot`/tab, JS slider mirrors | **2** ([ports/scripts-postprocess-detail-daemon.md](../ports/scripts-postprocess-detail-daemon.md)) |
| 23 | `sd-webui-joycaption-modified` | T, AC (PNG Info) | ~48 / 26 | 8.9 KB JS, `gr.Progress` ×3, Image `.upload` | **2** (ported `#/ext/joycaption`) |
| 24 | `sd-webui-language-diffusion` | Option patch | 0 / 0 | 10 locale JSONs, 19 KB JS | **2** (ported `/api/v2/i18n/*`) |
| 25 | `sd-webui-prompt-all-in-one-neo` | API, Set 1 | 0 / 0 | 708 KB Vue 3 bundle, 813 KB CSS, 46 `/physton_prompt/*` | **3** (native prompt tools) |
| 26 | `sd-webui-prompt-anchor` | S-AO, Set 2 | 8 / 0 | 10 KB JS reparenting above prompt | **2** |
| 27 | `sd-webui-prompt-queue` | T (HTML), API | 1 / 0 | 17.6 KB JS, 8 `/prompt-queue/*`, clicks Generate | **2** |
| 28 | `sd-webui-tagcomplete-neo` | Set 60, API | 0 / 0 | 140 KB JS, 16 `/tacapi/v1/*`, CSVs via `/file=` | **3** (native autocomplete) |
| 29–35 | `sd_forge_anima_{dave,freefuse,guidance,hires_guard,presets,regional,xattn_boost}` | S-AO | 6–105 / 1–2 | InputAccordion, sliders, preset registry (`presets` writes cross-script) | **1** |
| 36–37, 40 | `sd_forge_compile`, `sd_forge_controlllite`, `sd_forge_ipadapter` | S-AO / none | 4 / 0 (compile) | Compile panel; CN patchers/preprocessors | **1** |
| 38 | `sd_forge_controlnet` | S-AO, Set 7, AC (22 IDs), API | ~240 / ~75 | 6 KB JS, 4 routes, 4 `ForgeCanvas`/unit, RangeSlider, `State(UiControlNetUnit)`, OpenPose | **3** (native SPA panel) |
| 39 | `sd_forge_image_stitch` | S-AO | 15 / 6 | Interactive Gallery `.select(SelectData)`, paste | **1** |
| 41–42 | `sd_forge_lora`, `sd_forge_lora_schedule` | XN, Set 4, API / no UI | 7 / 4 (editor) | 2 `/sdapi/v1/*` routes; `HighlightedText` + `SelectData` | **2** (`lora`), **1** (`schedule`) |
| 43–49 | `sd_forge_{multidiffusion,neveroom,pid,radial,sparse,spectrum}`, `soft-inpainting` | S-AO | 4–37 / 0–4 | RangeSlider (`sparse`), `currentImg2imgSourceResolution` (`multidiffusion`), presets (`spectrum`) | **1** (except `sparse` **2**; [ports/forge-panels.md](../ports/forge-panels.md)) |
| 50 | `sd_forge_json_builder` (added `be6fa5d4`) | T (empty), JS only | 0 / 0 | 42 KB JS / 12 KB CSS | **2** (ported `#/ext/json-builder`, [ports/json-builder.md](../ports/json-builder.md)) |

## 2. Bundled `scripts/` (7) & `modules/processing_scripts/` (7)

| Group | Files | Notable mechanics |
| --- | --- | --- |
| `scripts/` (7) | `xyz_grid.py` (38/10), `prompt_matrix.py`, `prompts_from_file.py` (`gr.File(type="binary")`), `loopback.py`, `sd_upscale.py`, `postprocessing_upscale.py` (Extras, Tab->Number), `degrid.py` (Extras) | All Class 1; `xyz_grid.axis_options` extended by ADetailer, Detail Daemon, Dynamic Shift ([ports/scripts-postprocess-detail-daemon.md](../ports/scripts-postprocess-detail-daemon.md)). |
| `modules/processing_scripts/` (7) | `seed.py` (19/3, `_js` random/reuse), `sampler.py` (elem_ids hooked by 5 exts), `refiner.py`, `rescale_cfg.py`, `mahiro.py`, `comments.py` (no UI), `slg.py` (no UI, `slg_*` settings, added `be6fa5d4`) | Core built-in scripts (all Class 1). |

## 3. Architectural Takeaways & Settings Audit

- **Why Class 3 drove the SPA design**: `agent-scheduler` mutated `Blocks` post-launch (`children.pop()`, `root.fns` sniffing); PAIO injected a 708 KB Vue 3 app into Gradio's DOM; `tagcomplete` attached to 20+ textareas and fetched CSVs over `/file=`; `controlnet` wired 22 core IDs, 4 `ForgeCanvas` instances per unit, and server-side `UiControlNetUnit` state.
- **Native widgets required beyond basic controls**: `RangeSlider` (ADetailer, ControlNet, Sparse), browser `sigma-curve` replacing matplotlib `gr.Plot` (Detail Daemon), `HighlightedText` (LoRA metadata), native canvas (img2img + ControlNet), prompt editor/autocomplete API, job queue API, and `remi.pages` custom pages (Prompt Workshop, JoyCaption, JSON Builder).
- **Extension settings contract (105 keys)**: `tagcomplete` 60, `ADetailer` 12, `agent-scheduler` 9, `ControlNet` 7, `extra-options` 4, `LoRA` 4, `detail-daemon` 2, `prompt-anchor` 2, `PAIO` 1, Anima language options 3 (replaced by WebUI locale), plus `language-diffusion`. Recorded in `tests/fixtures/legacy_ui/extension_settings.json` and checked by `tests/test_remi_extension_settings.py`.
