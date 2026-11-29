# Remi Documentation

Start with the [README](../../README.md) ([简体中文](../../README.zh-CN.md)) for an overview and quick start, or the [usage guide](usage.md) ([简体中文](usage.zh-CN.md)) for the complete user reference.

## Using Remi

| Document | Audience & Scope |
| --- | --- |
| [README](../../README.md) / [README.zh-CN](../../README.zh-CN.md) | Overview, screenshots, quick start, supported model families |
| [usage.md](usage.md) / [usage.zh-CN.md](usage.zh-CN.md) | Every page, Anima & DiT features, install, launch flags, data, shortcuts, migration, security, troubleshooting |
| [Anima Generation Guide](../remi-anima-generation-guide.zh-CN.md) (zh-CN) | Anima presets, samplers, guidance, spatial tools, LoRA scheduling, conflict matrix |
| [api.md](api.md) | REST `/api/v2`, WebSocket events & binary previews, `/sdapi/v1`, auth, curl/Python examples |
| [security.md](security.md) | Threat model, security controls, `--listen`/TLS/proxy hardening, residual risks |
| [docker/README.md](../../docker/README.md) | NVIDIA CUDA & AMD ROCm image builds, volumes, and container flags |
| [licensing.md](licensing.md) | AGPL-3.0 §13 source offer (`--source-url`) and built-in extension license inventory |
| Built-in extension READMEs | Per-extension docs under `extensions-builtin/*/README*.md` (e.g. [Agent Scheduler](../../extensions-builtin/agent-scheduler/README.md), [Prompt Tools](../../extensions-builtin/sd-webui-prompt-all-in-one-neo/README.md)) |

## Developing for Remi

| Document | Scope |
| --- | --- |
| [extension-guide.md](extension-guide.md) | `remi.ui` v1, manifests, capabilities, actions, pages, `remi.testing`, `gr.X` → `ui.Y` porting |
| [architecture.md](architecture.md) | Backend layers (`remi.*`), `ModelCapability`, Pipelines/Recipes, `/api/v2` routes, auth, jobs |
| [schema-format.md](schema-format.md) | JSON schema contract between `remi.ui` and the React renderer |
| [frontend.md](frontend.md) · [webui/README.md](../../webui/README.md) | React 19 SPA structure, design tokens, API layer, widgets, i18n, tests, quick commands |
| [remi-architecture-notes.md](../remi-architecture-notes.md) · [backend/README.md](../../backend/README.md) | Anima runtime seams, design trade-offs, and `backend/` engine layout |
| [testing.md](testing.md) · [integration-checklist.md](integration-checklist.md) | `tools/check.sh` gates, real-server smoke tests, browser audit & evidence |
| [scorecard.md](scorecard.md) · [score-history.md](score-history.md) | Gradio-free rewrite acceptance criteria and scoring rounds |

## Runtime Lineage & Sync History

| Document | Scope |
| --- | --- |
| [upstream-absorption.md](upstream-absorption.md) | Forge Neo file mapping, in-tree divergences, pinning-test governance (`tools/upstream_forks.py`) |
| [upstream-pr-candidates.md](upstream-pr-candidates.md) | In-tree runtime fix inventory and refactoring priorities |
| Sync logs | [2026-11-22](../upstream-sync-2026-11-22.md) · [2026-11-18](../upstream-sync-2026-11-18.md) · [2026-10-27](../upstream-sync-2026-10-27.md) · [2026-10-14](../upstream-sync-2026-10-14.md) · [2026-10-02](../upstream-sync-2026-10-02.md) |

## Rewrite Records & Research

| Document | Scope |
| --- | --- |
| Rewrite inventories | [core-frontend-features.md](inventory/core-frontend-features.md) · [extensions.md](inventory/extensions.md) · [gradio-api-surface.md](inventory/gradio-api-surface.md) · [runtime-mechanics.md](inventory/runtime-mechanics.md) · [replatform plan](../research/webui-replatform-plan.zh-CN.md) |
| Extension port notes | [scripts / postprocess / detail-daemon](ports/scripts-postprocess-detail-daemon.md) · [forge-panels](ports/forge-panels.md) · [adetailer](ports/adetailer.md) · [json-builder](ports/json-builder.md) |
| Performance benchmarks | [inference-performance.md](../research/inference-performance.md) (CUDA/MPS/CPU) · [ui-performance.md](../research/ui-performance.md) (bundle, scroll, INP) |
| Research & strategy | [roadmap-2026-q4.zh-CN.md](../research/roadmap-2026-q4.zh-CN.md) · [competitive & architecture research](../research/competitive-and-architecture-research-2026-11.zh-CN.md) · [anima-generation-optimizations.md](../research/anima-generation-optimizations.md) · [readme-format-reference.md](../research/readme-format-reference.md) |
