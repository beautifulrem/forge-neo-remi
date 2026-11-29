# Inventory: Legacy Core Frontend Features (JS / CSS / HTML)

Historical inventory of the pre-rewrite core frontend layered on Gradio 4.40: `script.js` (227L), 31 `javascript/*.js` files (5,956L), `style.css` (1,865L / ~310 rules), 11 `html/*` templates, `modules_forge/forge_canvas/` (`canvas.js` 857L, `canvas.css` 161L, `canvas.html` 58L), 47 Python `_js`/`js` hook sites (40 distinct JS globals), 12 inline `onclick` templates, and 31 `opts` keys. Replaced by the native React SPA ([frontend.md](../frontend.md)).

## 1. Asset Injection & Global JS Runtime API

`ui_gradio_extensions.py` injected `window.localization`, `script.js`, core + extension `javascript/*.js` (global classic scripts) and `*.mjs` (modules), theme CSS, `style.css` files, `user.css`, and `canvas_head` via `file=<path>?<mtime>`. Settings reached JS only through a hidden `#settings_json` textarea whose `.value` setter was intercepted by `ui.js`.

| Global API (`script.js` / core JS) | Purpose (extension consumers) |
| --- | --- |
| `gradioApp()`, `get_uiCurrentTab[Content]()` | Root/shadowRoot accessor (17 ext files) and active tab query. |
| `onUiLoaded` (13), `onUiUpdate`, `onAfterUiUpdate`, `onUiTabChange`, `onOptionsChanged`, `onOptionsAvailable` | MutationObserver-driven lifecycle bus (`onUiLoaded` fired when `#txt2img_prompt` mounted). |
| `opts`, `window.localization`, `window.gradio_config` | Live settings dict (5 ext files), translation map, component metadata/version (`canvas.js` gated on `version.startsWith("4.")`). |
| `updateInput(el)`, `onEdit(...)`, `localSet/Get/Remove` | Synthetic bubbling `input` dispatch (4 ext files), debounced edit listener, safe storage. |
| `submit*`, `create_submit_args`, `requestProgress`, `randomId`, `selected_gallery_index*`, `switch_to_*`, `popup*`, `appendContextMenuOption`, `ForgeCanvas` | Generation wrappers, progress polling, gallery index queries, tab switching, global modal, context menus, and canvas widget (plus globals `True`/`False` in `canvas.js`). |

## 2. Core Frontend Modules

| Area | Legacy files | Key behavior |
| --- | --- | --- |
| **Shell & generation** | `script.js`, `ui.js` (483L), `progressbar.js` (228L), `contextMenus.js` | Global shortcuts (Ctrl/Cmd+Enter generate/interrupt, Alt+Enter skip, Esc interrupt); task IDs + localStorage restore; `/internal/progress` polling, ETA, browser-title progress, live-preview crossfade, screen wake lock; right-click "Generate forever"; "W x H" paste; reload polling `/internal/ping`; confirm-before-leave. |
| **Prompt editing** | `edit-attention.js`, `edit-order.js`, `history.js`, `promptDebounce.js`, `promptField.js`, `token-counters.js` | Ctrl/Cmd+Up/Down weight editing (`()`, `[]`, `<lora>`), Alt+Left/Right tag reorder, 16-state undo/redo (600 ms debounce), input debounce, spellcheck disable, 1 s idle token counter (`n/75`). |
| **Viewer & D&D** | `imageviewer.js` (276L), `imageviewerGamepad.js`, `generationParams.js`, `dragdrop.js`, `imageDragAndDrop.js`, `aspectRatioOverlay.js`, `notification.js` | Fullscreen lightbox (zoom, tile preview, S save, arrows, Esc, middle-click new tab, live preview, gamepad/horizontal wheel); selection-synced infotext; drag/drop PNG-info onto prompts & Ctrl+V paste into images; img2img aspect-ratio overlay; sound + unfocused desktop notifications. |
| **Extra Networks** | `extraNetworks.js` (801L), `html/extra-networks-*.html` | Multi-term AND search, sort (path/name/created/modified), collapsible directory tree, card click prompt toggle (`<lora>`/TI), compact prompt relocation, save preview, copy path, metadata & user-metadata popups, single-card refresh via `/sd_extra_networks/*`. |
| **ForgeCanvas** | `modules_forge/forge_canvas/canvas.{js,css,html}` (1,076L) | Upload/drop/paste, zoom/pan (wheel + right-drag), brush width/opacity/softness (W/A/S+wheel, E color, Shift eraser, contrast mask scribbles), 16-step undo/redo, R center, F fullscreen, Ctrl+X reset; synced via two hidden `LogicalImage` textareas polled every 100 ms. |
| **Settings, UI & tools** | `settings.js`, `ui_settings_hints.js`, `hints.js`, `localization.js`, `inputAccordion.js`, `resizeHandle.js`, `hires_fix.js`, `extensions.js`, `profilerVisualization.js`, `populateLicense.js`, `keepAlive.js`, `modelHelp.js` | Debounced settings search + category headings + comments/quicksettings popup; 28 static tooltips + `webui_tooltip`; full-string DOM localization (10 locales in `sd-webui-language-diffusion`, RTL, template export); checkbox-in-header `InputAccordion`; draggable `ResizeHandleRow` splitters; hires dim greying; extensions apply/update; startup profile table; background tab `rAF` keep-alive. |

## 3. Endpoints & Legacy DOM Coupling

- **Endpoints called**: `POST ./internal/progress`, `GET ./internal/{ping,quicksettings-hint,profile-startup}`, `GET ./sd_extra_networks/{thumb,metadata,get-single-card}`, `GET file=<path>?<mtime>`, `/webui-assets/css/sourcesanspro.css`, external `raw.githubusercontent.com/.../LICENSE` (14 files).
- **Gradio DOM coupling**: `gradio-app` shadowRoot, `gradio-<block>` classes, `.tab-nav > button.selected`, `.tabitem[style*="display"]`, `#<id> > label > textarea`, `.gradio-gallery .thumbnail-item.selected`, `[data-testid="image"]`, `.label-wrap.open`, `#audio_notification #waveform > div` shadowRoot audio, and hidden trigger buttons/textboxes (`*_token_button`, `change_checkpoint`, `*_extra_refresh_internal`, `settings_json`, etc.).

## 10. SPA Feature Checklist

- **A. App shell**: Tab ordering/hiding, light/dark themes, reactive `opts` + i18n, Reload UI + ping, confirm-before-leave, background keep-alive, footer (versions, startup profile, Civitai hash link).
- **B. Prompt editing**: Attention weight & tag-order shortcuts, undo/redo, debounce, spellcheck toggle, token counters, drop PNG onto prompt, clear confirm, paste params, styles multiselect & editor dialog.
- **C. Generation & progress**: Generate/Interrupt/Skip state machine, progress/ETA/title/wake-lock, live preview + restore after reload, Generate forever, Ctrl+Enter/Alt+Enter/Esc shortcuts, hires resolution preview, W×H paste/swap/detect/AR overlay, seed random/reuse, hires upscale button.
- **D. Gallery & viewer**: Selected-index actions (save/zip/open/send-to/seed/upscale/preview), selection-synced infotext, full lightbox (zoom/tile/keys/live preview/gamepad), send-to & img2img mode copy, clipboard paste/drop replace, audio & browser notifications.
- **E. Extra networks**: Checkpoints/LoRA/TI panes, search/arch filter/sort/tree/dirs views, toggle prompt tags, copy path, metadata & user-metadata editor, save/replace preview, card sizing.
- **F. Settings & Extensions**: Categorized nav + search + Show all, comments/quicksettings hints, model/VAE/preset bar, reload/unload/licenses/sysinfo actions; Extensions table (enable/update/check/install/config-state restore).
- **G. Canvas (ForgeCanvas)**: Upload/drop/paste, pan/zoom, brush/eraser/color/softness/contrast mask, undo/redo, keyboard shortcuts, fullscreen, two-way image + PNG-info sync (img2img, inpaint, ControlNet).
- **H–I. Tooltips, i18n & layout**: Static + per-control tooltips, 10-locale dictionary + RTL + export, resizable split columns, checkbox `InputAccordion`, global modal, context menu registry, sticky results/generate controls.

## 11. Latent Bugs & Dead Code Found

1. `extraNetworks.js` queried `#forge_ui_preset` as radio inputs even though it was a Dropdown (disabling arch filtering); also depended on `canvas.js` defining global `True = true`.
2. `imageMaskFix.js` targeted obsolete Gradio sketch DOM (dead under ForgeCanvas); `canvas.js` polled textareas every 100 ms and refused images if `gradio_config.version` lacked `"4."`.
3. `ui.js` `switch_to_*` used positional tab indices 0/1/2 (breaking with `ui_tab_order`/`hidden_tabs`), and `generationParams.js` matched English tab text.
4. Minor bugs/unused helpers: `toggleCss` used `==` instead of `=`; `extraNetworks.js` replaced only the first space; 6 helper globals (`ask_for_style_name`, `switchWidthHeight`, etc.) were unused by core.
