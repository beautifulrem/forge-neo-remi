# Changelog

Remi's releases, newest first. Formal releases are tagged `vX.Y.Z`, published on the [Releases page](https://github.com/beautifulrem/forge-neo-remi/releases) and followed by the `stable` branch; while the stage in brackets reads *alpha*, expect changes between versions. Every push to `remi` that passes the checks is also published as a **Nightly** prerelease (`vX.Y.Z-nightly.N`), which is never marked as the latest release. Updating, switching channel and rolling back: [usage guide](docs/remi-webui/usage.md#updating-and-rolling-back). How releases are made: [releasing.md](docs/remi-webui/releasing.md).

Add user-visible changes under **Unreleased** as they land (Added, Changed, Fixed, Removed; **Upgrade notes** for anything a user must do: a changed launch option, a data migration, a model to download again).

## Unreleased

### Added

- **FLUX.1 Fill, Depth and Canny [dev]**: Fill inpaints through img2img Inpaint and outpaints through Resize mode **Resize and Fill** (or the API with a padded image and mask); Depth and Canny take their control image from a ControlNet unit whose Model is **None**, as does FLUX.1 [dev] with the FLUX.1-Depth-dev-lora / FLUX.1-Canny-dev-lora LoRA (fp8, GGUF, low VRAM, on-the-fly LoRA and Nunchaku SVDQ). Single files, GGUF and Diffusers folders load. A unit the loaded model cannot take is skipped with a note in the generation info and in a `/api/v2/jobs` job's warnings ([usage guide](docs/remi-webui/usage.md#dit-families-controlnet-union--acceleration)). The weights are under the FLUX.1 [dev] Non-Commercial licence.

### Fixed

- **Models Remi does not run yet are refused by name**: LongCat-Image and Ovis-Image (read as FLUX.1 before), Chroma1-Radiance (read as Chroma), Qwen-Image-Layered and Mage-Flow (read as Qwen-Image), NewBie-Image (read as Neta Lumina), Ming-Image (read as Z-Image), Wan 2.2 Animate, Wan Animate 2, S2V and Wan-Dancer (read as Wan 2.1 text- or image-to-video) and a Cosmos-Predict2 or other Anima DiT without its LLM adapter (which ran with an uninitialized adapter) now stop with an error naming them, like the Wan variants in the [roadmap](ROADMAP.md). Cosmos-Predict2 14B and Video2World, HiDream-I1 / E1, Ideogram 4, MiniMax-H3, OmniGen2, Boogu-Image, HunyuanImage 2.1, HunyuanVideo, Kandinsky 5, LTX-2, PixArt-Sigma, Sana, AuraFlow and FLUX.1 Redux are named too, instead of "Failed to recognize model" or a bare assertion.
- **Low VRAM with a LoRA**: a LoRA on a layer streamed from system memory (`--lowvram`, or a model larger than the free VRAM) now merges exactly as on a layer kept in VRAM, so how much of the model fits no longer changes the image (before, the same LoRA gave a slightly different image at every split).
- **img2img, inpaint and FLUX.1 Fill repeat**: the VAE encodes an image to the mean of its latent distribution (as ComfyUI does) instead of adding noise from an unseeded generator, so the same request with the same seed gives the same image whatever ran before it. Images from these modes differ very slightly from earlier versions.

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
