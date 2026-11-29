# Inventory: Legacy Gradio API Surface (Gradio 4.40)

Historical AST inventory of `gradio==4.40.0`, `gradio_client==1.2.0`, and `gradio_rangeslider==0.0.8` usage across Forge Neo Remi prior to the UI rewrite. `backend/` and `extensions-builtin/forge_legacy_preprocessors/` had **0** Gradio references.

## 1. Headline Metrics

| Metric | Count |
| --- | --- |
| Files referencing Gradio (production / test) | 101 / 10 (37 of 49 built-in extensions) |
| Component/layout constructor sites (production, incl. repo wrappers) | 1,426 |
| Distinct Gradio classes constructed directly | 30 + `gradio_rangeslider.RangeSlider` (`Code` via settings only) |
| Event-listener registrations (production) | 319 (incl. 64 with `_js`/`js`, 29 JS-only `fn=None`) |
| `gr.update(...)` / `Cls.update(...)` sites (all / prod) | 323 / 319 |
| `gr.skip()` references (all / prod) | 90 / 89 |
| Settings `OptionInfo` declarations (explicit component class) | 422 (182 explicit; 240 default str/int/bool mapping) |
| FastAPI routes registered on Gradio app | 155 (`add_api_route` 42: core 11 + `/sdapi/v1` 31; extension decorators 113) + 1 mount |
| Monkeypatches / overrides of Gradio internals | 20 |

## 2. Public API, Wrappers & Submodule Usage

- **Imports**: `import gradio as gr` (105 sites), `from gradio.context import Context` (3), `from gradio_rangeslider import RangeSlider` (3: Sparse, ControlNet, ADetailer), plus targeted imports from `gradio.{blocks,component_meta,data_classes,events,networking,processing_utils,routes,utils}` and `gradio_client.utils` (`ui_tempdir.py` only).
- **Most-referenced `gr.*` symbols**: `update` (322), `Slider` (275), `Row` (195), `Textbox` (153), `Button` (146), `Dropdown` (128), `Checkbox` (99), `skip` (90), `Column` (70), `Markdown` (67), `Radio` (64), `Accordion` (60), `HTML` (56), `Number` (41), `Blocks` (38), `Group` (32), `TabItem` (22), `State` (20), `Tab` (20), `Tabs` (17), `Image` (11), `Request` (10), `CheckboxGroup` (10), `Gallery` (8), `Text` (8), `TextArea` (6), `File` (6), `Info`/`Warning` (4 each), `Progress` (3), `HighlightedText`/`SelectData`/`Plot`/`Code`/`ColorPicker`/`Files`/`Video` (2 each), `on`/`Audio`/`FileData`/`Box` (1 each).
- **Unused Gradio APIs**: `gr.Error`, `EventData`, `Interface`, `ChatInterface`, `Chatbot`, `DataFrame`, `JSON`, `Label`, `Model3D`, `Timer`, `Examples`, `ImageEditor`/`Sketchpad`, `.style()`, `every`, `batch`, `cancels`, `concurrency_limit`, `stream_every`.
- **Repo wrappers (`modules/ui_components.py`, `forge_canvas/canvas.py`)**: `FormComponent` (`get_expected_parent -> gr.components.Form`), `ToolButton` (32 sites), `FormRow` (44), `FormColumn` (8), `FormGroup` (3), `FormHTML` (2), `FormColorPicker` (8 settings), `ResizeHandleRow` (4), `DropdownMulti` (13 settings), `DropdownEditable` (1), `InputAccordion`/`InputAccordionImpl` (24), `ForgeCanvas` (8) + `LogicalImage(gr.Textbox)` (2).
- **Instance internals accessed**: `Blocks.fns` / `default_config` / `blocks` / `temp_file_sets`; `Block._id`, `parent`, `children`, `add()`, `render()`, manual zero-arg `__enter__`/`__exit__()`, `get_block_name()`, `preprocess`/`postprocess` overrides, and post-init attribute mutations by `ui_loadsave.py` (exact `type(x)` checks) and `ui_common.create_refresh_button`.

## 3. Event Listeners & Special Types

| Event | Count | Key kwargs / notes |
| --- | --- | --- |
| `.click` | 154 | `fn`, `inputs`, `outputs`, `show_progress` (`False` 135x / `'hidden'` 8x), `_js`/`js`, `queue=False` |
| `.change` | 94 | Fires on user and programmatic updates; includes `State` and `LogicalImage` |
| `.then` / `.success` | 28 / 2 | Chained on `Dependency`; patched `.then` accepts `_js` |
| `.select` | 17 | `Tab`/`TabItem`, `Gallery` (`image_stitch`), `HighlightedText` (`sd_forge_lora`) |
| `.input` / `.load` / `.release` | 7 / 6+3 / 6 | `.load` includes 3 `Context.root_block.load` sites (`main_entry`, `ForgeCanvas`) |
| `.submit` / `.upload` / `.clear` / `.blur` / `gr.on` | 2 / 1 / 1 / 1 / 1 | `gr.on(..., trigger_mode='always_last')` in `anima-artist-scheduled-mixer` |

- **Injection & updates**: `gr.Request` (10 handlers, reads `.username` only), `gr.SelectData` (2 handlers: LoRA metadata, ImageStitch), `gr.Progress(track_tqdm=True)` (3 JoyCaption handlers), `gr.Info`/`gr.Warning` (4 each), `gr.State` (16 sites + 1 setting; ControlNet stores dataclass `UiControlNetUnit`). `gr.update` kwargs cover `value`, `visible`, `interactive`, `choices`, `lines`, `selected_index`, `info`, plus `minimum`/`maximum`/`step`/`label` via `**dict`.

## 4. Monkeypatches (20 Sites)

| Area | Targets & purpose |
| --- | --- |
| `modules/gradio_extensions.py` (13) | Patches `Component.__init__` and `BlockContext.__init__` (before/after hooks, `webui_tooltip`, `gradio-<block>` classes), `Block.get_config` / `Blocks.get_config_file` (tooltip prop, strip `example_inputs`), `component_meta.{create_or_modify_pyi,updateable}` (no `.pyi`), `repair()` across all components/layouts (drop unknown kwargs, `source->sources`, `_js->js` `EventWrapper`, `cls.update=gr.update`), `Dependency.then(_js=...)`, and `gr.Box = gr.Group`. |
| `modules/ui_tempdir.py` (2) | Replaces `processing_utils.save_pil_to_cache` (PNG text chunks + `already_saved_as` reuse) and `async_move_files_to_cache` (`temp_file_sets` allowlist). |
| Template, theme & launch (5) | `ui_gradio_extensions.py` wraps `TemplateResponse` for JS/CSS injection; `ui_components.py` patches `Dropdown.get_expected_parent`; `canvas.py` suppresses `.pyi`; `ui.py` stubs `version_check`/`get_local_ip_address`; `patch_basic.py` fixes `url_ok`; `shared_gradio_themes.py` adds lightbox vars; `webui.py` edits `app.user_middleware`; `agent-scheduler/file_guard.py` wraps `/file=` ASGI routes. |

## 5. FastAPI Routes & Area Distribution

| Owner | Routes / UI footprint |
| --- | --- |
| Core (`modules/ui.py`, `progress.py`, `ui_extra_networks.py`, `api/api.py`) | 11 core routes (`/internal/{ping,progress,pending-tasks,quicksettings-hint,profile-startup,sysinfo,sysinfo-download}`, `/sd_extra_networks/{thumb,cover-images,metadata,get-single-card}`), `/webui-assets` static mount, 31 `/sdapi/v1/*` routes; 436 ctors / 143 events in `modules/`, 7 ctors / 8 events in `modules_forge/`, 84 ctors / 17 events in `scripts/`. |
| Extensions with routes (7) | `sd-webui-prompt-all-in-one-neo` (46 `/physton_prompt/*`), `agent-scheduler` (34 `/agent-scheduler/v1/*`, 48 ctors / 10 events, post-launch `with root:` mutation), `sd-webui-tagcomplete-neo` (16 `/tacapi/v1/*`, 60 settings), `sd-webui-prompt-queue` (8 `/prompt-queue/*`), `sd_forge_controlnet` (4 `/controlnet/*`, 71 ctors / 22 events), `ADetailer-Neo` (3 `/adetailer/v1/*`, 80 ctors / 11 events), `sd_forge_lora` (2 `/sdapi/v1/*`, 9 ctors / 4 events). |
| Largest extension UIs (no routes) | `sd-forge-prompt-workshop` (108 ctors / 11 events), `sd_forge_anima_guidance` (77 / 1), `sd-webui-joycaption-modified` (74 / 13), `anima-lora-stage-scheduler` (59 / 19), `anima-artist-scheduled-mixer` (57 / 17; 828 runtime blocks), `sd-webui-detail-daemon` (33 / 8), `sd_forge_spectrum` (27 / 3), `sd-postprocess-suite` (25 / 6), `sd_forge_anima_freefuse` (25 / 1). |
| Gradio HTTP surface used by JS | `GET /`, `/config` (`window.gradio_config`), `GET /file=<path>` (JS/CSS/temp images/CSVs), `/upload`, `/queue/join` + `/queue/data` (directly posted to by `repeat-generate-4NEO`), `/login`, `/docs`, `/redoc`. |
