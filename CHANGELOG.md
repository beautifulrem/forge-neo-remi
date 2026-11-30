# Changelog

Remi's releases, newest first. Formal releases are tagged `vX.Y.Z`, published on the [Releases page](https://github.com/beautifulrem/forge-neo-remi/releases) and followed by the `stable` branch; while the stage in brackets reads *alpha*, expect changes between versions. Every push to `remi` that passes the checks is also published as a **Nightly** prerelease (`vX.Y.Z-nightly.N`), which is never marked as the latest release. Updating, switching channel and rolling back: [usage guide](docs/remi-webui/usage.md#updating-and-rolling-back). How releases are made: [releasing.md](docs/remi-webui/releasing.md).

Add user-visible changes under **Unreleased** as they land (Added, Changed, Fixed, Removed; **Upgrade notes** for anything a user must do: a changed launch option, a data migration, a model to download again).

## Unreleased

## 0.0.1 (alpha) - 2026-12-01

The first formal release of Forge Neo Remi, based on Forge Neo 2.33. Until now Remi was only available as the head of the `remi` branch; from this release on, the `stable` branch follows the latest release and the `remi` branch is the development channel.

### Highlights

- **Web interface**: a React app served by FastAPI in place of Gradio: light and dark themes, a phone layout, keyboard shortcuts and a command palette, English and 简体中文 without a reload, and **Workflow Advice** for the loaded model.
- **Queue and pipelines**: a job queue stored on disk (reorder, pause, edit, duplicate, search the history), **Recipes**, and **Linear Pipelines**.
- **Gallery and editing**: search and filters, **Boards**, image **lineage**, side-by-side comparison with a parameter diff, and an img2img editor with layers, masks and selections.
- **Prompt tools**: tag completion, history and favorites, a **Prompt Upsampler**, and a **JSON Builder** for layout-aware models.
- **Models**: Anima (2B, 2.9B, 3.8B, v1 progressive adapter, MXFP8 and GGUF), Qwen-Image and Qwen-Image 2.1, FLUX.3 / FLUX.2 / FLUX.1 Kontext, Z-Image, ERNIE-Image, MOSS-Image, Krea 2, Bria Fibo 2.0 and FIBO, with the classic SD 1.x / SDXL families and Wan 2.2 14B ([supported models](README.md#supported-models)).
- **Extensions and API**: the versioned `remi.ui` v1 extension API with manifests and a Diagnostics page, the REST and WebSocket API `/api/v2`, and `/sdapi/v1`.

### Added

- Versioned releases: `REMI_VERSION` 0.0.1 in the alpha stage, shown at startup, on **Settings → Server and models** and in `GET /api/v2/server/status` (`release`: version, stage, channel, commit).
- Release channels: the `stable` branch (the latest release), Nightly prereleases built from every push to `remi` that passes the checks, and the `remi` branch itself.
- Data snapshots: when a different Remi version first opens `remi-data/`, the databases and `config.json` are copied to `remi-data/backups/` (the newest three are kept); `python -m remi.data_version list | snapshot | restore NAME` lists, takes and restores them. A Remi older than the data's layout refuses to start instead of writing into it.

### Upgrade notes

- Existing installations that track `remi` keep doing so. To follow releases only: `git fetch origin --tags && git switch stable`.
- `REMI_VERSION` was `1.0.0` before any release and is now `0.0.1`. A third-party extension whose `remi-extension.json` declares `min_remi_version` above 0.0.1 is reported as incompatible in **Extensions → Diagnostics** (it still loads).
