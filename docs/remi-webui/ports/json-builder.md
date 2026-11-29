# Port: JSON Builder (`sd_forge_json_builder`)

Ported 2026-10-27 (Forge Neo `c6c2b43d` / `be6fa5d4`). Because upstream only registered an empty `on_ui_tabs` Gradio tab with JS/CSS (`main.js`, `compile.js`, `decompile.js`, `style.css`), there is no `Script.ui()` snapshot ([upstream-absorption.md §3](../upstream-absorption.md#3-procedure)).

## Architecture Mapping

| Upstream | Remi |
| --- | --- |
| `scripts/builder.py` (`gr.Blocks()`) | `pages.register(Page("json-builder", "JSON Builder", "braces", widget="json-builder"))` (`#/ext/json-builder`). |
| `javascript/main.js`, `style.css` | `webui/src/pages/custom/json-builder/` (`index.tsx`, `LayoutCanvas.tsx`, `draft.ts`, `store.ts`, `view.ts`) + Tailwind; JS/CSS deleted. |
| `javascript/compile.js`, `decompile.js` | `compile.ts` (`compilePrompt`), `decompile.ts` (`decompilePrompt`, `splitPrompt`); browser-only (no server compiler action). |
| DOM writes to `#txt2img_*` | `deliver(tab, [{ owner: "core", values: { prompt, width, height } }])` via `features/send-to`. |

## Capabilities & Upstream Differences

- **Visual layout editing**: 16 px-snapped width/height or MP + aspect ratio presets; canvas type, caption, meta tags, and appended `Extra`; draggable/resizable `object`/`character`/`text` boxes (>=16 px) with wheel zoom, pan, keyboard nudge, and inline double-click editing; **Save/Load JSON** (`layout.json`) and **Load prompt…** / **Load from txt2img / img2img**.
- **Compiler parity**: Byte-identical output to upstream `compile.js` (verified across 20,000 random drafts), except `true`/`false`/`null` are parsed as JSON literals and rejected by field checks (matching OpenMOSS `compile_prompt.py`).
- **Remi enhancements**: Unescapes `\(` on load (re-escaped on compile); **Load prompt…** preserves trailing `Extra`; localized `DraftError` templates (`draft-text.ts`); persists drafts in browser storage (`remi-json-builder`); warns with a toast when canvas exceeds form limits (`txt2img` 4096, `img2img` 2048) while still sending; downloads `layout.json` directly instead of `prompt()`.

## FLUX.3 Layout Prompts (Remi)

The Summary **Prompt format** switch (`MOSS-Image` / `FLUX.3`, `flux3.ts`) compiles the same canvas into BFL `bbox.py` format: global caption citing `<id>` + JSON array of `{"id", "bbox": [y_min, x_min, y_max, x_max], "desc"}` on a 0–1000 canvas.

- Auto-numbered IDs (`object_N`, `person_N`, `En_Text_N` with `Text reading "<wording>"`); uncited items appended under `Elements: …`, meta tags under `Style: …`; parentheses unescaped; `Extra` on its own line.
- Load actions auto-detect FLUX.3 layout prompts and fold IDs/`Elements:`/`Style:` back into fields.
- Server protocol lives in `backend/nn/flux3_layout.py` (`split_caption`, `reconcile_boxes`, `layout_problems`) and drives OpenAI-compatible prompt upsampling when FLUX.3 is active.

## Tests

- **Vitest** (`webui/src/pages/custom/json-builder/*.test.ts(x)`): compiler parity/errors, decompile/split, draft/view/store/i18n, canvas interactions, and send/load flows.
- **Pytest** (`extensions-builtin/sd_forge_json_builder/tests/`): page registration, tab settings, unload, Gradio/JS/CSS ban, SPA view/icon existence, and zh-CN title.
