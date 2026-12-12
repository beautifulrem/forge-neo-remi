# Remi WebUI Architecture

Gradio-free architecture replacing Forge Neo's Gradio UI with a declarative Python parameter model (`remi.ui`), FastAPI control plane (`remi.server`), and React SPA (`webui/`), while keeping `scripts.Script` processing hooks and `/sdapi/v1` intact.

## Layers

```
webui/         React 19 + Vite 8 + Tailwind 4 + Base UI SPA (built to webui/dist)
   | REST /api/v2/*  ·  WebSocket /api/v2/ws  ·  /assets, /files/*
remi/server/   FastAPI app factory, routes, auth/CSP, static SPA, WS hub
remi/jobs/     SQLite persistent queue, linear multi-stage chains + stage cache
remi/worker/   WorkerProtocol, RuntimeBridge, SubprocessWorker, WorkerPool, MlxSidecarWorker
remi/recipes.py Cross-model parameter Recipes store (SQLite)
remi/ui/       Declarative parameter/layout DSL (REMI_API_VERSION = "1.0"), manifest, schema, actions
remi/core/     Generation forms, tab schema, ModelCapability bridge, infotext, conflicts, presets, extension model-folder refresh hooks (`model_refresh.py`)
remi/pages/    Extension pages (replaces on_ui_tabs)
modules/       Processing pipeline, scripts runtime (requires_capabilities, cleanup), options
backend/       Inference engines, DiT capability registry (dit_registry, model_capabilities, dit_control_patch)
```

- **Strict layer boundary (`tests/test_remi_layers.py`):** Scripts, pages, and built-in extensions use `remi.ui`, `remi.pages`, `remi.core` (and domain packages like `remi.prompt_tools`/`remi.networks`), never importing `remi.server` or reading `app.state.services`. Uploads/outputs flow exclusively through `ctx.files` (`ui.ActionFiles`).

## `remi.ui` — Declarative Parameter Model

- **Inputs:** `Toggle` (with optional `locks="owner.param"`), `Slider` (auto-int when bounds/step/default are ints; clamped), `RangeSlider` (`[low, high]`), `Number` (rejects out-of-bounds), `Text` (`prompt=True` -> CodeMirror editor), `Choice` / `MultiChoice` (static or per-request callable choices, `type="index"`, `same=ui.without_model_hash`), `Seed`, `Color`, `Image` (`image`/`mask`/`sketch` with `source=` canvas layering), `ImageList`, `File`, `Json`, `Custom` (`webui/src/widgets/<name>`), `State`.
- **Common input kwargs:** `label`, `info`, `hint`, `visible_if`, `enabled_if`, `inactive_if`, `infotext`, `paste`, `preset`, `exclusive=(group, member)`, `on_change`, `on_input`, `width`, `hidden`, `persist`, `submit`, `arg=False` (`ScriptLayout.tools`, excluded from positional processing args). All labels are English keys translated via `localizations/*.json`.
- **Layout & conditions:** `Section(title, enable=Toggle)` (replaces `InputAccordion`), `Group`, `Row`, `Column`, `Tabs(bind=)`, `Tab`, `Markdown`, `Html`, `Separator`, `Button`, `Gallery`, `Output`, `Slot`. JSON conditions (`ui.param`, `all_of`, `any_of`, `not_`) evaluate client-side with Python equality semantics.
- **Actions (`@ui.action`):** Receive `(self, ctx, values)` and return patches (`{param: {...}, "owner.param": {...}, "__toast__", "__outputs__", "__settings__", "__refresh__", "__advice__", "__capabilities__}`). Support per-action `timeout=` (ignored on `gpu=True`, which queues behind generation with max 4 waiters) and record failures/timeouts in `remi.ui.manifest.diagnostics`.
- **API v1 & Manifest (`remi/ui/version.py`, `manifest.py`, `remi/testing.py`):** `REMI_API_VERSION = "1.0"`. Optional `remi-extension.json` declares `api_version` (SemVer range), `min_remi_version` (vs `REMI_VERSION`), `requires_capabilities`, and `requires_widgets`. `assert_extension_contract()` verifies Gradio-free compliance, layering, schemas, actions, and locales.
- **Full-stack `ModelCapability` & `DiTControlPatch`:** `backend/nn/dit_registry.py` (Anima, MOSS-Image/Kromoss, Krea 2, FLUX.3 Klein, Qwen-Image-2.1) and lazy `dit_capabilities_ext.py` (Z-Image, ERNIE-Image, Fibo 2.0) feed `ModelCapabilitySummary` into `GET /schema/{tab}`, model-bar badges, `Script.requires_capabilities` folding (`applicable` + `Sentence` reason), and pre-submit `AdviceItem` one-click fixes. `backend/nn/dit_control_patch.py` unifies zero-gated `control_blocks.*` control patches for Qwen-2.1 and Z-Image; `sd_forge_spectrum/lib_spectrum/modes.py` adds `TaylorSeer` and `MagCache`.
- **Scripts, Pages & Settings:** `ScriptRunner.build_layouts()` derives positional `args_from`/`args_to`, defaults, infotext, and presets from `params()` (or `param_order`); unported/failing scripts are disabled and listed in bootstrap `not_ported`. `remi.pages.register(Page(...))` registers schema-rendered pages (with background `start_task` + `__task__`/`__cancel__`) or custom SPA views (`widget="json-builder"`). `OptionInfo` maps `ui.*` components via `remi/ui/settings.py` (core settings use `OptionMarkdown`, never `OptionHTML`).

## `remi.core` — Generation Forms

`remi/core/forms.py` and `tabs.py` define `txt2img`, `img2img`, and `extras` core schemas, UI preset patches (`forge_preset`), and cross-param `check_core` rules (`forms.py`); jobs run them through the named entry points `run_txt2img` (`modules/txt2img.py`), `run_img2img` (`modules/img2img.py`), and `run_extras_named` (`modules/postprocessing.py`) under `remi.core.job.job_state`. `remi/core/infotext.py` drives paste/send-to/`/sdapi` infotext parsing; `remi/core/actions.py` serves `swap_dimensions`, `hr_resolution`, `__conflicts__`, `__preset__`, `__advice__`, and `__forge_preset__` (`gpu=True` via `modules_forge.main_entry`).

## HTTP API v2 (`/api/v2`)

Pydantic models in `remi/server/models.py` generate `webui/src/api/openapi.json` (`tools/export_openapi.py --check`). Rejected values return `422` ([schema-format.md §3](schema-format.md#3-values-validation-and-errors)); refused operations (`Refused`, `JobError`, `RecipeError`, extension admin) return `{detail, template, params}`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/app` | Bootstrap: version, features, tabs, pages, locales, options subset, models summary, `not_ported`, `auth`, `queue` |
| GET | `/schema/{tab}` | Core form + scripts (`layout`, `defaults`, `requires_capabilities`, `applicable`), active `capabilities`, initial `advice` |
| GET | `/pages`, `/pages/{id}` | Registered extension pages and schema ([schema-format.md §8](schema-format.md#8-page-schema-get-apiv2pagesid)) |
| POST | `/actions/{owner}/{action}`, `/rules/derive` | Run form/page/settings actions (`core.__conflicts__`, `__advice__`, `__preset__`, `__forge_preset__`); derive conflicts + advice |
| GET | `/presets`, `/presets/{name}?tab=` | Anima and UI presets and form patches |
| GET/POST/PATCH/DELETE | `/recipes[/{id}[/apply]\|/export\|/import]` | Cross-model Recipes (`remi/recipes.py`) with capability/conflict-checked application |
| GET/POST/DELETE | `/chains[/preview\|/{id}[/rerun\|/pause\|/resume\|/cancel]\|/templates[/{id}]]` | Multi-stage linear pipelines (1–8 stages: `prompt_upsample`, `generate`, `refine`, `finish`) with content-hashed stage cache & partial re-run |
| POST/GET/PUT/PATCH/DELETE | `/jobs[/{id}[/interrupt\|/skip\|/retry\|/duplicate\|/params]]`, `/jobs/{star,clear-history}` | Persistent queue submission (`Idempotency-Key` 10 min dedup, `repeat`, `forever`, `upscale_from`), history search, control |
| GET/POST | `/queue[/items\|/reorder\|/move\|/pause\|/resume\|/stop-forever]`, `/interrupt`, `/queue/import[/{source}]` | Queue status/O(1) reorder/pause, global interrupt, read-only Agent Scheduler & Prompt Queue import |
| POST/GET/DELETE | `/uploads`, `/files/{id}`, `/thumbs/{id}`, `/outputs[/{id}\|/save\|/refresh\|/open-folder]` | Content-sniffed streaming uploads, opaque-ID file/WebP serving, output indexing/save/local folder open |
| GET/POST/PATCH/DELETE | `/boards[/{id}[/items[/remove\|/{file_id}]]]`, `/gallery[/facets\|/{id}[/lineage\|/reveal]\|/star\|/delete\|/zip\|/compare]`, `/pnginfo` | Project boards, indexed gallery (`gallery_meta` in `files.db`), lineage graph, parameter diff, PNG Info |
| GET/POST | `/models[/refresh\|/unload\|/reload\|/loaded\|/hashes]` | Checkpoints, VAE/TE modules, samplers/schedulers/upscalers, background hashing |
| GET/PATCH/PUT/POST | `/networks[/{kind}[/facets\|/{name}/meta\|/{name}/preview\|/{name}/open-folder\|/refresh]]` | LoRA/embeddings/checkpoints/VAE/TE + extension `ExtraNetworksPage` index, header/sidecar metadata, covers |
| GET/PATCH/POST/PUT/DELETE | `/options[/validate]`, `/styles[/{name}\|/apply]`, `/infotext/{parse,image}`, `/i18n/{locale}`, `/prompt/tokens` | Settings schema & atomic validation/apply, prompt styles, infotext parse, merged locale catalogs, token counts |
| GET/POST/PUT/PATCH/DELETE | `/prompt-tools/{config,complete,usage,lookup,translate,generate,upsample,translation-key,groups,refresh,history,collections,favorites*}` | Tag completion, translation, LLM prompt generation, multimodal/local Prompt Upsampler (interruptible), history/favorites |
| GET/PATCH/POST/DELETE | `/extensions[/diagnostics\|/check-updates\|/{name}[/check]\|/update\|/install\|/config-states[/{id}[/restore]]]` | Extension management, manifest/runtime diagnostics, bounded no-prompt git ops, config-state backups (`remi/extensions_admin.py`) |
| GET | `/extensions/index?url=&refresh=` | Server-fetched extension index (default `WEBUI_EXTENSIONS_INDEX` or `DEFAULT_INDEX_URL` in `remi/extensions_admin.py`; cached 10 min; 403 without extension access) |
| GET/POST | `/workers[/{id}[/restart]]`, `/auth/{status,login,logout}`, `/server/{status,reload,restart}`, `/sysinfo[/check]`, `/licenses`, `/user-assets/{name}` | Worker pool status/restart, auth & AGPL §13 `source_url`, in-process reload / restart, redacted sysinfo, licenses, `user.css`/`notification.mp3` |

`/internal/*` and `/sdapi/v1` (with `--api`/`--nowebui`) mount on the same FastAPI app.

## WebSocket, Server & Workers

- **WebSocket (`/api/v2/ws`):** Flat JSON text events (`hello`, `queue.changed`, `job.*`, `options.changed`, `networks.changed`, `outputs.changed`, `model.*`, `chain.*`, `pong`, `resync`) plus binary preview frames (`<BBII` header: `type=1`, `fmt=1 JPEG|2 WebP`, `job_seq`, `step`, payload). `PreviewEncoder` encodes small previews inline on the generation thread (0.1–0.5 ms) and larger/throttled ones off-thread, publishing `job.progress` alongside each frame so the event loop and SPA coalesce to one paint per step (`progress-gate.ts` + `paint-batch.ts`). Encoding pauses when no client is visible.
- **Process lifecycle & services (`<data>/remi-data`):** Process-wide `Services` survive "Reload UI" (which drains the running job before rebuilding FastAPI): event bus, `files.db`, `jobs.db` (WAL; jobs + chains + templates), `recipes.db`, progress monitor, preview encoder, and hourly housekeeping (pruning unreferenced uploads/unsaved outputs and stale stage cache entries past `remi_upload_retention_days`, preserving starred/board/queued items).
- **Worker isolation (`remi/worker/`):** `RuntimeBridge` + `WorkerProtocol` define JSON/file-ID/binary-preview IPC for `InProcessWorker` (default), `--worker-process` (`SubprocessWorker`), `--worker-gpus` (`WorkerPool`), and `--worker-mlx` (`MlxSidecarWorker`). With a subprocess/pool configured, `QueueDispatch` (`remi/worker/dispatch.py`) hands claimed jobs to worker children (one queue loop per worker): the Forge child re-boots `webui` with the whitelisted launch flags but serves no HTTP or WebSocket — extension hooks and `shared.opts` are per-process, so the child applies an immutable per-job `shared.opts` snapshot (registered inference options only, secrets filtered) with a job-id `samples_filename_pattern` prefix, and registers outputs itself; the parent validates result outputs against `files.db` rather than re-saving, and the IPC carries JSON scalars, file IDs and binary preview frames only. Workers start lazily on the first job and the pool supervisor respawns them after a crash. `mlx_model` on `POST /jobs` explicitly routes a job to the sidecar (basic txt2img fields only; 409 when unavailable, and the sidecar requires the `mflux-generate` command — the `mflux` package alone reports unavailable), and the route survives retry/duplicate/forever; a queued `mlx_model` job fails rather than falling back to the in-process executor. `/sdapi/v1` stays served by the in-process server.
- **Security & SPA serving:** `--auth`/`--auth-file`, throttled logins, loopback `Host` & cross-site write/WS/subresource checks (`extension_route_guard`), `--forwarded-allow-ips`, base headers `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`, `X-Robots-Tag: noindex, nofollow`, and hash-based CSP ([security.md](security.md)). `webui/dist` serves as fallback with precompressed `.br`/`.gz` `/assets` cached 1 year and `index.html` (`window.__REMI_ROOT__` for `--subpath`) served `no-cache`; `launch.py` auto-builds via pnpm when sources/lockfile change (`REMI_SKIP_WEBUI_BUILD=1` skips).

## Built-in Extension Porting & Gradio Removal

- **Porting rule:** Replace `ui()` with `params()` preserving exact positional argument order, move `on_ui_tabs` to `remi.pages`, drop extension `javascript/`/`style.css` in favor of declarations/widgets/core SPA features, keep processing + tests, and pin against legacy snapshots.
- **Retired legacy APIs (`410 Gone`):** `/agent-scheduler/v1/*`, `/prompt-queue/*`, `/tacapi/v1/*`, `/physton_prompt/*`, and `/file=` return `410 Gone` naming `/api/v2/jobs`, `/queue/*`, and `/prompt-tools/*`. Dropped extension settings (27 of 105 recorded in `extension_settings.json`) are documented in each extension's README (`tests/test_remi_extension_settings.py`).
- **Gradio removal:** Zero `gradio`/`gradio_client`/`gradio_rangeslider` imports or requirements (`tests/test_dependencies.py`, ruff `TID251`). Deleted: `modules/ui*.py`, `forge_canvas/`, `javascript/`, `script.js`, `style.css`, Gradio `html/` templates, `on_ui_tabs`/`on_{before,after}_component`, `remi/ui/legacy*`, and Gradio-only settings (`tests/test_remi_option_consumers.py` ensures every remaining setting has a reader).

| Kept legacy artifact | Non-UI reason |
|---|---|
| `modules/ui_extra_networks.py` -> `extra_networks_pages.py` | Gradio-free `ExtraNetworksPage` data registry for A1111 extensions |
| `modules_forge/main_entry.py`, `modules/extras.py:run_modelmerger`, `html/licenses.html`, `util.plaintext_to_html` | Model switching, Checkpoint Merger task, `/api/v2/licenses` data, `/sdapi/v1/extra-*` `html_info` |
| `OptionInfo.{html,js}`, `util.open_folder`, `set_named_arg`, no-op CLI flags (`--share`, `--ui-config-file`, etc.) | Third-party extension & launch-script compatibility (`--share` warns & sets non-local mode) |
| `legacy_ui_<tab>.json` fixtures & `tools/record_legacy_ui.py` | Porting regression contracts; `record_legacy_ui.py --requirements` derives an isolated external Gradio env (`tools/legacy_ui_env.sh`) from git history without adding Gradio to the repo |
