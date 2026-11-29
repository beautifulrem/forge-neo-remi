# Upstream Sync — 2026-11-22

Git merge of Forge Neo `neo` at [`5998fb39`](https://github.com/Haoming02/sd-webui-forge-classic/commit/5998fb39ea347dfe3a72a8ec88a971e909ed8738) (3 commits: runtime `d6f18e36`, UI `db117cb2`, docs `5998fb39`; previous base `89e2e09d`, [2026-11-18](upstream-sync-2026-11-18.md)), following [upstream-absorption.md](remi-webui/upstream-absorption.md). No upstream commit touched Remi forks.

## User-Facing Changes

- **GGUF reload fidelity**: `ForgeOperationsGGUF` layers keep `ParameterGGUF` quantization across reloads; non-GGUF layers dequantize on load (`backend/operations.py`, `backend/state_dict.py`).
- **JSON Builder rework**: Per-item colors, canvas background previews, rich `FieldEditor` modal with styles, direct **Load from txt2img / img2img**, expandable item list, help dialog, proportional box rescaling on committed size changes, and **Extra** placed on its own line.
- **Version**: Forge Neo `2.33` (`modules_forge/forge_version.py`).

## Commit Classification

| Category | Upstream commit / files | Remi integration |
| --- | --- | --- |
| **Runtime (merged)** | `d6f18e36` (`backend/operations.py`, `backend/state_dict.py`) | `ForgeOperationsGGUF` stores `_initial_device`/`_computation_dtype` instead of one-shot `dummy` so reloads re-wrap `ParameterGGUF` (with nvfp4 repack); `state_dict.py` dequantizes only for non-GGUF modules and skips `gguf_cls` on meta-assign. |
| **UI translated** | `db117cb2` (JSON Builder rework) | Landed in `webui/src/pages/custom/json-builder/`: stepped spawn offsets, `rescaleBox` on committed `setSize(w, h, true)`, `--chart-N` per-item colors, ephemeral canvas background (blob URL or `api.fileUrl`), expandable item list, help dialog, `FieldEditor` modal (`LazyPromptEditor` + `api.styles.apply` with stale-reply guard instead of `/internal/json_builder_prompt_styles`), `FileSection` **Load from txt2img / img2img** via `getFormStore(tab)`, and multi-line Extra output with space-flattened captions. |
| **Adapted / kept** | `5998fb39`, `README.md`, `sd_forge_json_builder/scripts/builder.py`, `main.js`, `style.css` | Took `forge_version.py` 2.33; adapted README notes (en/zh-CN); kept `json-builder` as standalone custom page (not in Networks); kept Gradio `main.js`/`style.css` deleted. |

## Validation

- **`tools/check.sh --strict`**: Initial run passed 55/59 steps (1,929 core pytest, 1,345 Vitest, 148 Playwright); after regenerating `openapi.json` for `2.33`, removing an unused test import, and typing a `LayoutDraft` fixture, `ruff:tests`, `contract:openapi`, `pnpm:build`, and `test_openapi_covers_the_api_and_the_export_is_current` all passed.
- **Contracts & targeted suites**: 80 CRLF files unchanged; `/sdapi/v1` contract matches `5998fb39`; 14 pytest (GGUF + JSON Builder), 97 Vitest (`json-builder` + locales), Playwright JSON Builder flow, and 8 `@axe-core/playwright` audits across 16 states passed (0 violations).
- **Real-model smoke** (`tools/smoke_real.py`, Anima Turbo): 10/12 passed; the 2 failures match pre-sync baseline pixel-parity drift (mean 8.3677, max 247 on both `/sdapi/v1` and `/api/v2/jobs`, predating this sync). Pre-sync vs post-sync RGBA pixel diff across all 5 outputs is `0` (max diff `0`); infotext, img2img, inpaint, Extras, and lifecycle checks pass.
- **Pending GPU**: Real GGUF checkpoint load and model switch on GPU (unit tests use synthetic Q8_0 weights on CPU).
