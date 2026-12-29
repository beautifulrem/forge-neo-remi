# Remi WebUI — Tests & Quality Gates

One command runs every automated gate of `tools/check.sh` (see [CI & Remote Validation](#ci--remote-validation)):

```sh
tools/check.sh                      # full suite (~10 min, 3 parallel lanes)
tools/check.sh --skip e2e           # exclude steps by name/prefix (comma-separated)
tools/check.sh --only env,ruff,ty   # fast Gradio-free env, Ruff lint/format, and ty typecheck
tools/check.sh --only ruff,pytest   # run selected steps ("pytest" = core + all extensions)
tools/check.sh --list               # print step names
tools/check.sh --strict             # fail on skipped steps (e.g. missing legacy Gradio env)
tools/check.sh --serial             # run steps sequentially
tools/check.sh --e2e-workers N      # override Playwright worker count
tools/check.sh --e2e-shard I/N      # run Playwright E2E shard I of N (--shard=I/N)
```

## Gate Pipeline (`tools/check.sh`)

The Ruff and ty steps read exact `==` pins from `requirements-dev.txt`. For each tool, the script tries a matching version in the selected Python environment, then on `PATH`, then through `uvx` with the pinned version. Each declaration of the tool must use the same unconditional exact version. A missing, ranged, conditional, wildcard or conflicting version fails the affected steps. You can still run unrelated steps with `--only`.

Three parallel lanes execute concurrently — `python` (`env:gradio-free`, `ruff`, `ty`, `pytest:tests`), `suites` (extension suites, contracts, `legacy-ui`, `i18n:server`), and `frontend` (`pnpm:install` -> `pnpm:vitest`) — then `pytest:coverage` once the `python` and `suites` lanes finish, and `e2e` once every other lane has finished. `COMMANDLINE_ARGS` is stripped so shell env flags never leak into test runs; logs go to `$REMI_CHECK_LOGS`.

| Step | Scope |
|---|---|
| `env:gradio-free` | Fails if `$PYTHON` can import `gradio`, `gradio_client`, or `gradio_rangeslider`. |
| `ruff:{remi,tests,extensions,core,syntax}` | Strict rules (`E,I,B,UP,SIM,C4,RUF,PIE,PLE`) on Remi-owned Python; Forge legacy rules on shared runtime; repo-wide `E9` + `TID251` (bans `gradio*` and `from tests import ...`). |
| `ruff:format` | `ruff format --check` on Remi-owned Python (`line-length = 1024`, avoiding upstream CRLF files tracked by `contract:line-endings`). |
| `ty:{remote,remi}` | Pinned `ty check --extra-search-path modules_forge/packages --output-format concise` on `tools/remote` and `remi`. |
| `pytest:tests` | `pytest tests -m "not spa_build" --cov=remi` (`>= 92%` coverage floor on `remi/`). |
| `pytest:extensions` | One batched `pytest extensions-builtin/*/tests --import-mode=importlib` run over every extension's suite. |
| `pytest:coverage` | `tools/check_coverage.py strict`: `>= 90%` line coverage per Remi file outside `remi/` over combined pytest data. |
| `contract:openapi` | `tools/export_openapi.py --check`: `webui/src/api/openapi.json` matches FastAPI. |
| `contract:sdapi` | `tools/sdapi_contract.py`: `/sdapi/v1` route/model parity against last absorbed Neo commit. |
| `contract:settings` / `contract:schemas` | `tools/dump_settings.py --check` and `webui/tools/dump_schemas.py --check`. |
| `contract:line-endings` | `tools/check_line_endings.py`: preserves CRLF on `tools/upstream_crlf.txt` ([upstream-absorption.md §3](upstream-absorption.md#3-procedure)). |
| `legacy-ui` / `legacy-ui:fixtures` | `tools/record_legacy_ui.py --self-test` and `--fixtures --check` (40 recordings / 70 files via `../remi-gradio-env` or `$REMI_LEGACY_PYTHON`; skips without Gradio env unless `--strict`; [upstream-absorption.md §2.5](upstream-absorption.md#25-a-new-built-in-extension-upstream)). |
| `i18n:server` / `i18n:spa` | `tests/test_remi_core_zh_cn.py` and `webui/src/locales/locales.test.ts` (100% `zh-CN` & placeholder parity). |
| `pnpm:install` / `pnpm:build` / `pnpm:lint` | Frozen lockfile install, `tsc -b` + Vite build, oxlint (`--deny-warnings`). |
| `api-docs` | `pytest tests/test_remi_api_docs.py -m spa_build --noconftest`: validates vendored Swagger UI / ReDoc bundles in `webui/dist`. |
| `perf:bundle` | `webui/tools/perf/bundle.mjs --check` against `budget.json` (`<= 300 KB` initial, `<= 150 KB` per route). |
| `pnpm:vitest` | Vitest (jsdom) + V8 coverage floors (lines 85%, statements 79.5%, functions 75%, branches 69.5%). |
| `e2e` | Playwright mock-backend specs including axe-core WCAG 2.x A/AA scans. |

- **Resource leak checks:** `pyproject.toml` turns `ResourceWarning` and `PytestUnraisableExceptionWarning` into errors; close SQLite handles explicitly (`contextlib.closing` / `store.close()`). Debug with `PYTHONTRACEMALLOC=20`.
- **Cross-language fixtures:** Regenerate Python->TS parity fixtures with `REMI_REGEN_FIXTURES=1` (`anima-lora-stage-scheduler`, `anima-lora-layer-weight`) or `REMI_UPDATE_CONTRACT=1` (`sd_forge_controlnet`).

## End-to-End Suites (`webui/tests/e2e`)

`pnpm test:e2e` launches Vite in mock mode (`$REMI_E2E_PORT`, default `5199`; `check.sh` uses `5299`), warms routes in `global-setup.ts`, and fails on uncaught page/console errors (3 workers locally, 2 on CI via `REMI_E2E_WORKERS`):

- **Core flows:** `generate.spec.ts` (preview, Esc interrupt, batch order, Skip, forever, shortcuts, mobile), `canvas.spec.ts` (inpaint mask, sketch, zoom, undo/redo, drop/paste), `library.spec.ts` (gallery, compare, PNG Info, queue reorder), `extras.spec.ts` (upscale, Hires/Refiner, `inactive_if` dimming), `flows.spec.ts` (settings `Mod+S`, networks `Alt+N`, `zh-CN` live switch, RTL, `user.css`, palette).
- **Admin, workbench & quality:** `extensions.spec.ts` (mock URL/index install, updates, backup restore), `auth.spec.ts` (`--auth` login/re-auth), `workbench.spec.ts` (capabilities, advice, boards, lineage, pipelines, recipes, JSON Builder), `workbench_integration.spec.ts` (worker health, live-preview buffering, error recovery, compare diff, pipeline cache, recipe apply), `layout.spec.ts` (responsive panes/toolbars/toasts), `a11y.spec.ts` (axe-core light/dark/mobile + forced colors + focus traps).
- **Real-server specs:** `browser-apis.spec.ts` (`@real`: wake lock, notifications, sound, gamepad) and `extensions-real.spec.ts` (`@fixture`: local git HTTP host).

## Every extension end to end on a tiny model

`tests/test_remi_extensions_e2e.py` (in `pytest:tests`, ~2–5 min on CPU, offline) runs every built-in extension and `scripts/` / `modules/processing_scripts/` script through a real server and `POST /api/v2/jobs`:

- `tools/tiny_anima.py` synthesizes a ~40 MB seeded toy Anima checkpoint (28 blocks width 64, 2-layer Qwen3, width-8 VAE), Refiner checkpoint, test LoRAs/LoKr (`tools/anima_test_loras.py`), Anima Control-LLLite, and YOLOv8n ADetailer detector.
- Each case verifies completion without script errors, converted hook args, infotext keys, expected pixel change (or exact identity for no-op extensions), and `POST /api/v2/infotext/parse` pixel/infotext round-trip. New extensions fail the suite until added to `CASES` (`tests/remi_extensions_e2e.py`) or justified in `NOT_RUN` (`tests/test_remi_extensions_e2e.py`).

```sh
$PYTHON tests/remi_extensions_e2e.py /tmp/remi-e2e /tmp/remi-e2e.json --only dave,refiner,adetailer
$PYTHON tools/tiny_anima.py serve --data-dir /tmp/remi-tiny --port 7899 --cpu --api
```

- **Gradio-free generation proof:** `tests/test_remi_gradio_free_generation.py` runs `launch.py` via `tiny_anima.py serve` under `-X importtime` with an import hook blocking `gradio*`, generates via `POST /api/v2/jobs`, and asserts zero Gradio import attempts. The same suite is parametrized over the default in-process queue and a real `--worker-process` Forge child (`tiny_anima.py serve ... --cpu --api --worker-process`): in the child mode the jobs run in a different PID (`GET /api/v2/workers`), an options PATCH switching `sd_model_checkpoint` loads the requested checkpoint per job in the child, and no worker process outlives the server.

## Real-Server Smoke, Browser Audit & Benchmarks

Not run by `tools/check.sh` or CI (require real weights / GPU or MPS):

```sh
# Real-model parity + Anima features + ESRGAN/ControlNet/ADetailer + browser APIs
$PYTHON tools/smoke_real.py [--features] [--models] [--browser] [--report <file>.json]
$PYTHON tools/smoke_browser.py --base-url http://127.0.0.1:7860

# Loopback git HTTP + extension index lifecycle (~4 min, no model load)
$PYTHON tools/smoke_extensions.py [--browser] [--report <file>.json]

# Playwright + axe audit of every page against a running server
cd webui && node tools/audit/real-server.mjs --base http://127.0.0.1:7860 --out /tmp/audit --expand 1 --axe all
```

- **`smoke_real.py`** verifies Gradio-free interpreter, pixel-identical txt2img parity against `tests/fixtures/parity/anima_turbo_txt2img_seed12345.png` (`/sdapi/v1` and `/api/v2/jobs`), img2img, masked inpaint, and Extras Lanczos. `--features` adds seeded LoRA/LoKr/Refiner (`tools/anima_test_loras.py`), Layer Weight, Stage Scheduler, FreeFuse, Sparse Attention (deterministic MPS reference), and replaced-setting paste round-trips. `--models` checks `models/ESRGAN`, `models/ControlNet`, and `models/adetailer/face_yolov8n.pt` (mock-tested in `tests/test_smoke_real_models.py`).
- **Performance tooling:** `tools/perf/{fixtures,serve_traced,startup,bench_inference}.py`, `webui/tools/perf/{bundle,browser}.mjs`.
- **Speed and pictures of real checkpoints:** `$PYTHON tools/perf/bench_models.py plan.json <folder>` starts the WebUI and lets the plan's variants take turns on the prompts of `tools/perf/prompts.json`; it records how long the text encoder, model loading, every DiT step, the VAE, the upscaler and saving take, and goes on where it stopped when run again. `tools/perf/score_images.py` compares the pictures: `same` (PSNR, SSIM, LPIPS) for caches and quantization, `prompt` (a vision model answers questions about each picture) and `sheet --blind` for methods that draw another picture. `bench_accel_suite.py` uses small random-weight models and says nothing about real speed or quality.

## CI & Remote Validation

`.github/workflows/check.yml` splits `tools/check.sh --strict` into three jobs (Python, SPA build/lint/unit, and a 3-shard SPA Playwright E2E matrix, excluding local-only `legacy-ui*`) behind a path filter and a final Ubuntu `gate` job (`Check gate`). Both `ruff:format` and `ty` (`ty:remote`, `ty:remi`) run as blocking steps inside `tools/check.sh`. For Linux CPU / NVIDIA CUDA validation via Modal, see `tools/remote/README.md` and `tools/remote/modal_validate.py`.

```sh
PYTHON=/path/to/gradio-free/python tools/check.sh --only env,ruff,ty,pytest,contract,i18n:server --strict
PYTHON=/path/to/gradio-free/python tools/check.sh --only pnpm,i18n:spa,api-docs,perf --strict
tools/check.sh --only e2e --e2e-shard 1/3 --strict  # matrix shards 1/3, 2/3, 3/3
```
