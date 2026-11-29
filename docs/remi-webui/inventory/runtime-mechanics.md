# Inventory: Legacy Runtime Mechanics (Gradio 4.40)

Historical reference of the pre-rewrite Gradio 4.40.0 server/browser runtime in Forge Neo Remi (superseded by [architecture.md](../architecture.md)). Documents the execution semantics, concurrency, data contracts, and DOM hooks the old WebUI depended on.

## 1. Startup, Launch & Reload Lifecycle

- **Main-thread model loop**: `launch.py -> launch_utils.start()` starts `webui.webui()` (or `webui.api_only()` under `--nowebui`) on a daemon thread and runs `main_thread.loop()` forever on the process main thread.
- **Import-time patching**: `initialize.imports()` sets `GRADIO_ANALYTICS_ENABLED=False`, imports `gradio`, and loads `modules/gradio_extensions.py` (installing all Gradio monkeypatches) before building UI modules. `ui.py` stubs `gradio.utils.version_check` and `get_local_ip_address`.
- **`webui_worker()` loop**: Cleans temp PNGs -> `before_ui_callback()` -> `ui.create_ui()` -> `demo.queue(default_concurrency_limit=32)` (unless `--no-gradio-queue`) -> `demo.launch(..., prevent_thread_lock=True, auth=..., allowed_paths=[data_path, canvas_js_root_path], root_path=...)` returning `(app, local_url, share_url)`.
- **Post-launch wiring**: Rebuilds middleware via `setup_middleware(app)` (GZip + CORS), mounts `/internal/*`, `/webui-assets`, `/sd_extra_networks/*`, and `/sdapi/v1/*` (`--api`), runs `app_started_callback(shared.demo, app)` inside `extension_route_guard`, then waits on `wait_for_server_command()` (`stop` closes; `restart` closes, reloads script modules, and relaunches on the same port while JS polls `./internal/ping`).
- **Headless `--nowebui`**: Plain `FastAPI` with `app_started_callback(None, app)`; `Api.__init__` still runs `ui.create_ui()` headless to populate script runners and `paste_fields`.
- **HTML/CSS injection**: `reload_javascript()` wraps `TemplateResponse` to inject localization JSON, `script.js`, core + extension `javascript/*.js` / `*.mjs`, and `<meta name="referrer" content="no-referrer">` before `</head>`, and `style.css` + `user.css` + theme background CSS before `</body>`. `ForgeCanvas` adds `canvas.css`/`canvas.js` via `Blocks(head=...)`.

## 2. `create_ui()` Composition & Blocks Semantics

`ui.create_ui()` builds standalone sub-`Blocks` (txt2img, img2img, extras, PNG Info, Checkpoint Merger, Settings, extension `ui_tabs_callback()`, Extensions), renders each via `interface.render()` into the root `demo` `Tabs(elem_id="tabs")` (ordered by `opts.ui_tab_order`, excluding `opts.hidden_tabs`), connects quicksettings, paste/send-to bindings, `UiLoadsave`, and `main_entry.forge_main_entry()`.

- **Required Blocks mechanics**: Sub-`Blocks.render()` merging `blocks`/`fns`/`temp_file_sets`; cross-Blocks component refs (e.g. `dummy_component`); `Context.root_block.load(...)`; `render=False` + deferred `.render()`; manual zero-arg `__enter__()`/`__exit__()`; `block.parent`/`children`/`add()` introspection; and post-launch `with root:` mutation (`agent-scheduler` adding Enqueue events/tabs inside `on_app_started`).
- **Script plumbing (`modules/scripts.py`)**: Slot 0 of `ScriptRunner.inputs` is the selectable script `Dropdown(type="index")`; each script records `[args_from:args_to]` and `custom_script_source`. Patched `Component.__init__`/`BlockContext.__init__` fire `before_component`/`after_component` synchronously with constructor kwargs.

## 3. Generation Wiring, Queuing & Progress

| Tab | Fixed inputs | Outputs | Execution thread |
| --- | --- | --- | --- |
| txt2img | 26 (`dummy -> id_task`, prompts, styles, dims, hires, `override_settings`) + `scripts_txt2img.inputs` | `[gallery, video, generation_info, infotext, html_log]` | Worker pool -> `queue_lock` -> `main_thread` |
| txt2img upscale | `dummy`, `gallery`, `dummy_number` (selected index), `generation_info` + `txt2img_inputs[1:]` | `[gallery, generation_info, infotext, html_log]` | Worker pool -> `queue_lock` -> `main_thread` |
| img2img | 40 (`dummy`, mode tab, prompts, 7 `LogicalImage` + 2 `gr.Image`, mask/resize/batch controls) + custom inputs | `[gallery, video, generation_info, infotext, html_log]` | Worker pool -> `queue_lock` -> `main_thread` |
| Extras | 8 (`dummy`, `gr.State(0)` tab index, RGBA image, `gr.Files`, dirs, show toggle, video) + postproc script dicts | `[gallery, infotext, ""]` | Worker pool -> `queue_lock` (no `main_thread`) |

- **Concurrency**: `call_queue.queue_lock` (`FIFOLock`) serializes GPU work across UI and `/sdapi/v1`; `demo.queue(default_concurrency_limit=32)` keeps worker threads free so interrupt, skip, paste, token counters, and `/internal/progress` run while a generation blocks.
- **Wrappers**: `wrap_gradio_gpu_call` registers `task(...)` in `progress.py`, acquires `queue_lock`, runs `state.begin/end`, records raw returns in `recorded_results`, runs `torch_gc()`, and appends timing/VRAM stats HTML to `res[-1]`. Errors map `main_thread.last_exception` (e.g. `"OOM"`) into error HTML; `.then(fn=cleanup)` unloads weights on OOM.
- **Progress & live preview**: `POST /internal/progress` returns `{active, queued, completed, progress, eta, live_preview, id_live_preview, textinfo}` with base64 PNG/JPEG/WebP/GIF previews when `id_live_preview` advances; `restore_progress` spins until completion.

## 4. Event Model & Value Contracts

- **Listeners & chaining**: `.click`, `.change` (fires on user and programmatic updates), `.input` (user only), `.submit`, `.blur`, `.release`, `.select`, `.upload`, `.load` (per page load across all merged Blocks, plus callable `value=`), `gr.on(triggers=..., trigger_mode=...)`, `.then` (always runs), and `.success` (stops on exception). `show_progress` accepts `bool` (`False -> "hidden"`).
- **JS hooks (`js` / `_js`)**: Receive `[...input_values, ...output_values]`; return value replaces inputs (or outputs when `fn=None`), wrapped into `[res]` iff `(fn ? len(inputs)==1 : len(outputs)==1)` and non-array. Extra JS values are silently truncated; fewer raise.
- **Arg & output binding**: Signature inspection follows `__wrapped__` to inject `gr.Request` (`.username`), `gr.SelectData`, and `gr.Progress(track_tqdm=True)` by annotation/default; omitted trailing args take defaults or `None`. Outputs tolerate extra return values (ignored), wrap single outputs, store `gr.State` per session, and apply `{"__type__": "update", ...}` (`gr.update`/`gr.skip`) by rebuilding per-session component copies (normalizing `choices` and dropping `None` except `value`). `gr.Info`/`gr.Warning` emit toasts; generators yield intermediate updates (JoyCaption).
- **Component & file contracts**: `LogicalImage(gr.Textbox)` converts PNG data-URLs <-> PIL RGBA and caches `.infotext` on the instance. `InputAccordion` pairs a hidden Checkbox (`<id>-checkbox`) with an Accordion. `gr.Image(type="pil")` preserves `.info` (PNG text) and `.filename`; `gr.Gallery(type="pil")` exchanges `[(PIL, caption)]`; `gr.Files` yields `NamedString` (`type="binary"` yields `bytes`). `ui_tempdir.py` monkeypatches `save_pil_to_cache` (reusing `already_saved_as` via `demo.temp_file_sets[0]` or writing PNG with text chunks) and `async_move_files_to_cache` (`/file=<path>` allowlisted via `temp_file_sets`, `allowed_paths`, upload dir, and cache).

## 5. Core Subsystems & Legacy Contracts

- **Settings & presets**: `ui_settings.py` maps 279+ `OptionInfo` entries (str->Textbox, int->Number, bool->Checkbox, plus explicit classes and `FormRow` toggles), exposes all options to JS via hidden `#settings_json` textarea (`value` setter intercepted by `ui.js`), and runs `demo.load(get_settings_values)` on page load. `main_entry.py` wires `forge_ui_preset`, checkpoints, modules, dtype, and chained `on_refresh_checkpoint` callbacks.
- **Config & paste**: `ui_loadsave.py` mutates attributes (`value`, `visible`, `minimum`, `maximum`, `step`, `selected`, `open`) before serialization using **exact `type(x)` checks** (excluding subclasses like `DropdownMulti`). `infotext_utils.py` maintains `paste_fields[tab]` (`PasteField`), handles Gallery/Image send-to (`extract_image_from_gallery`), parses infotext with `type(output.value)` casting, and populates `override_settings`.
- **Extra networks & DOM**: `ui_extra_networks.py` renders raw card HTML with inline `onclick` handlers (`cardClicked`, `selectCheckpoint`, `saveCardPreview`) via `interface.load` and FastAPI `/sd_extra_networks/*` routes. Bundled JS relied on hidden components remaining mounted in DOM, `gradio-<blockname>` classes, `#tabs > .tab-nav > button.selected`, `.thumbnail-item.selected`, `updateInput()` synthetic `input` events, `window.gradio_config`, and `onUiLoaded` observing `#txt2img_prompt`.

## 6. Notable Legacy Quirks Found During Tracing

| Quirk | Behavior in Gradio 4.40 |
| --- | --- |
| `restore_progress` arity | `recorded_results` has 5 elements (incl. video), restore has 4 outputs; extra value truncated and slots shifted. |
| `detect_image_size_btn` | JS returns 3 values for 2 Python inputs; Gradio silently truncates the 3rd value. |
| `create_submit_args` | Strips trailing 3–5 output values by testing `Array.isArray(res[len-5])`, dropping an input if the last script control is an array. |
| `save_pil_to_file` | Patched signature lacks `name` kwarg expected by Gradio `Image(type="filepath")`. |
| `LogicalImage.infotext` / `open_folder` | `.infotext` is shared across sessions; `open_folder` indexed `images[i]["name"]` (Gradio 3 dict) and silently failed. |
| `queue=False` toasts & CORS | `gr.Info`/`gr.Warning` dropped when `queue=False`; `webui.py` CORS filter missed `CustomCORSMiddleware`. |
