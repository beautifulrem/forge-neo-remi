# Ports: `scripts/`, Post Processing Suite, Detail Daemon, `mobile`, `prompt-bracket-checker`

Ported 2026-10-15: `ui()` converted to `params()`, processing unchanged, zero Gradio imports. Each port is verified against pre-port `ui()` snapshots via `tests/legacy_ui_contract.py` (checking order, kind, label, info text, default, bounds, choices, infotext keys, paste hooks, Gradio ban, and zh-CN coverage):

| Port | Snapshot | Parity test |
| --- | --- | --- |
| `scripts/` | `tests/fixtures/legacy_ui/<script>_<tab>.json` | `tests/test_scripts_xyz_grid.py`, `tests/test_scripts_ported.py` |
| Post Processing Suite | `extensions-builtin/sd-postprocess-suite/tests/fixtures/legacy_ui_<tab>.json` | `…/sd-postprocess-suite/tests/test_postprocess_suite_params.py` |
| Detail Daemon | `extensions-builtin/sd-webui-detail-daemon/tests/fixtures/legacy_ui_<tab>.json` | `…/sd-webui-detail-daemon/tests/test_detail_daemon_params.py` |

## UI-Only Params Come Last

Always-on UI-only inputs (preset pickers, previews) are appended **after** legacy `param_order` arguments so positional `/sdapi` clients and `process()` see unchanged leading args. Selectable scripts keep exact arity (Prompts from File stays 4).

| Script | Trailing params | How processing ignores them |
| --- | --- | --- |
| Post Processing Suite | txt2img `send` (`pp-send`), `preset` (both tabs) | `P.unflatten` reads pipeline prefix; `_apply_mode` reads img2img mode only on img2img. |
| Detail Daemon | `daemon` (bound tab), `curves` (`sigma-curve`) | `process` slices 12 values per daemon (`(12n + 2) // 12 == n`). |

## Ported Scripts & Extensions

- **X/Y/Z plot**: `x_type`/`y_type`/`z_type` use `type="index"` choices reading module-level `axis_options` dynamically (keeping `AxisOption*`, `apply_*`, `format_*` API intact for extensions). Values use `xyz-values` (`multichoice -> custom`); `axis_choices` fetches all list axes in one shared call and refreshes on `options.changed` or per-axis `axis_x|y|z` / `fill_x|y|z` actions. Visibility uses static `visible_if` over `Script.listed_axes` (axes must register by `on_before_ui`). Actions: `axis_x|y|z`, `text_mode`, `fill_x|y|z`, `swap_xy|yz|xz`; infotext keys preserved.
- **Prompt matrix, Loopback, SD upscale**: Unchanged arguments (`param_order` where visual order differs); SD upscale keeps callable `type="index"` upscaler choices.
- **Prompts from File or Textbox**: Combined into `text-file` (`text -> custom`, 4 args preserved); reads UTF-8 client-side without upload and auto-grows (`lines=2..20`).
- **Extras (Upscale & DeGrid)**: Hidden `upscale_mode` choice (`0`/`1`, `number -> choice`) bound via `Tabs(bind=)`, actions `swap_size`/`refresh_upscalers`/`upscaler_scale`, `enabled_if` on Upscaler 2. DeGrid keeps identical params.
- **Post Processing Suite**: Generated from `lib_postprocess.pipeline.STAGES` as collapsed lazy sections (141 inputs mount on open). `.cube` LUT uses `File` upload (`remi/files.py` `TEXT_EXTENSIONS`). Preset actions (`preset_load|save|delete|refresh`) manage copies under `presets/luts/`. `pp-send` runs `apply_send` on the selected txt2img result and delivers `__outputs__.sent` to img2img/inpaint; `pp_send.js` deleted.
- **Detail Daemon**: Replaces matplotlib `gr.Plot` with browser `sigma-curve` (`webui/src/widgets/sigma-curve/schedule.ts`, verified against 16-case `schedule.fixture.json`, opacity `0.1 + (1 - fade) * 0.7`). Daemon tabs bind to hidden `daemon`; JS mirrors and `style.css` deleted; all current and legacy `DD_*` paste keys preserved.

## Deleted: `mobile`, `prompt-bracket-checker`

Both JS-only extensions are now native SPA features:

- **`mobile`**: Responsive phone layout in `webui/src/pages/generate/index.tsx` (`ParamsColumn sticky="bottom"`) keeps stage/history first and run controls reachable.
- **`prompt-bracket-checker`**: Prompt editor underlines unmatched `()`, `[]`, `{}` (respecting escapes) and announces status via live region (`webui/src/features/prompt-editor/tokenize.ts` `bracketProblems`).

## Widgets & Localization

| Widget | Value | Props |
| --- | --- | --- |
| `xyz-values` | `string[]` | `{axis, action}` |
| `text-file` | `string` | `{accept, lines, max_lines, placeholder}` |
| `sigma-curve` | unused | `{daemons: [{prefix, title, value}], tab, enable}` |
| `pp-send` | unused | `{action, target}` |

Widget chrome lives in `widgets/<name>/locales/<locale>.json` (`widget:<name>`); schema strings live in `localizations/zh_CN.json` (overlapping strings must match `webui/src/locales/zh-CN.json`; `sd-webui-language-diffusion` merges last). Extension test suites use unique module names (`pp_suite_testlib`, `detail_daemon_testlib`) to run together in one pytest session.
