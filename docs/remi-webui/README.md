# Remi Documentation

Start with the [README](../../README.md) ([简体中文](../../README.zh-CN.md)) for an overview and quick start, or the [usage guide](usage.md) ([简体中文](usage.zh-CN.md)) for the complete user reference.

## Using Remi

| Document | Audience & Scope |
| --- | --- |
| [README](../../README.md) / [README.zh-CN](../../README.zh-CN.md) | Overview, screenshots, quick start, supported model families |
| [usage.md](usage.md) / [usage.zh-CN.md](usage.zh-CN.md) | Every page, Anima & DiT features, install, launch flags, data, shortcuts, migration, security, troubleshooting |
| [Anima Generation Guide](../remi-anima-generation-guide.zh-CN.md) (zh-CN) | Anima presets, samplers, guidance, spatial tools, LoRA scheduling, conflict matrix |
| [api.md](api.md) | REST `/api/v2`, WebSocket events & binary previews, `/sdapi/v1`, auth, curl/Python examples |
| [security.md](security.md) · [SECURITY.md](../../SECURITY.md) | Threat model, security controls, `--listen`/TLS/proxy hardening, residual risks; how to report a vulnerability |
| [docker/README.md](../../docker/README.md) | NVIDIA CUDA & AMD ROCm image builds, volumes, and container flags |
| [licensing.md](licensing.md) | AGPL-3.0 §13 source offer (`--source-url`) and built-in extension license inventory |
| Built-in extension READMEs | Per-extension docs under `extensions-builtin/*/README*.md` (e.g. [Agent Scheduler](../../extensions-builtin/agent-scheduler/README.md), [Prompt Tools](../../extensions-builtin/sd-webui-prompt-all-in-one-neo/README.md)) |

## Developing for Remi

| Document | Scope |
| --- | --- |
| [CONTRIBUTING.md](../../CONTRIBUTING.md) | Issue reports, PR rules, required checks |
| [extension-guide.md](extension-guide.md) | `remi.ui` v1, manifests, capabilities, actions, pages, `remi.testing`, `gr.X` → `ui.Y` porting |
| [architecture.md](architecture.md) | Backend layers (`remi.*`), `ModelCapability`, Pipelines/Recipes, `/api/v2` routes, auth, jobs |
| [schema-format.md](schema-format.md) | JSON schema contract between `remi.ui` and the React renderer |
| [frontend.md](frontend.md) · [webui/README.md](../../webui/README.md) | React 19 SPA structure, design tokens, API layer, widgets, i18n, tests, quick commands |
| [remi-architecture-notes.md](../remi-architecture-notes.md) · [backend/README.md](../../backend/README.md) | Anima runtime seams, design trade-offs, and `backend/` engine layout |
| [releasing.md](releasing.md) · [CHANGELOG.md](../../CHANGELOG.md) | Versions, the stable / Nightly / development channels, cutting a release, data migrations, a bad release |
| [testing.md](testing.md) | `tools/check.sh` gates, real-server smoke tests, browser audit |
| [upstream-absorption.md](upstream-absorption.md) | Forge Neo file mapping, in-tree divergences, pinning-test governance (`tools/upstream_forks.py`), sync procedure |
| [tools/remote/README.md](../../tools/remote/README.md) | Optional Modal cloud validation of the working tree |
