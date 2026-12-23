<div align="center">

# Forge Neo Remi

**A Forge Neo–based image generation web UI with a React interface, a persistent job queue, and support for current DiT models.**

[English](README.md) | [简体中文](README.zh-CN.md)

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Latest release](https://img.shields.io/github/v/release/beautifulrem/forge-neo-remi?label=release&color=8A2BE2)](https://github.com/beautifulrem/forge-neo-remi/releases/latest)
[![Upstream: Forge Neo](https://img.shields.io/badge/upstream-Forge%20Neo-2ea44f)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)

<img src="docs/images/readme/hero-en.webp" alt="The Generate view of Forge Neo Remi with a generated Forge Remi logo" width="100%">

</div>

Forge Neo Remi is a downstream branch of [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo), which itself descends from [Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) and the [AUTOMATIC1111 WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui). It keeps Forge Neo's generation engine, model folders, settings, and `/sdapi/v1` API, and replaces the Gradio interface with a FastAPI server and a React web app. Jobs go through a queue stored on disk, so history and pending work survive a restart.

> [!IMPORTANT]
> Remi is an independent project, not an official Forge Neo release. Third-party extensions that build a Gradio UI do not load until they are ported to Remi's extension API; scripts that only hook into processing keep working. See [Migrating from the Gradio UI](docs/remi-webui/usage.md#migrating-from-the-gradio-ui).

## Features

- **Web interface**: light and dark themes, a phone layout, keyboard shortcuts and a command palette, and English / 简体中文 switching without a reload. Panels appear only for the models that support them, and **Workflow Advice** suggests settings for the loaded model.
- **Queue and pipelines**: reorder, pause, edit, and duplicate jobs; search the job history. **Recipes** save reusable parameter sets, and **Linear Pipelines** chain prompt upsampling, generation, refinement, and finishing into one job. Open a run to see its own cache preview. Import legacy queues from the Queue menu. Live job progress stays visible when the WebSocket reconnects. Generation runs in the server process by default; `--worker-process` / `--worker-gpus` opt into supervised Forge child workers and `--worker-mlx` into an Apple Silicon MLX sidecar (per-job `mlx_model`).
- **Gallery and editing**: search and filter outputs, sort them into **Boards**, trace how an image was made (**lineage**), and compare two images side by side with a parameter diff. The img2img editor has layers, masks, and selections, and shows results in place on the canvas. New outputs appear automatically in the newest-first view.
- **Prompt tools**: tag completion, history and favorites, a **Prompt Upsampler**, and a **JSON Builder** for layout-aware models (MOSS-Image, FLUX.3, Bria Fibo 2.0). The Networks editor reports when the browser cannot copy a generated prompt. Oversized training numbers are omitted from model summaries.
- **Anima**: 2B, 2.9B, and 3.8B checkpoints, LoRA and ControlNet-LLLite reuse across model sizes, dedicated samplers and guidance methods, and **Anima Remi Presets** that switch off conflicting options before sampling ([details](docs/remi-webui/usage.md#anima-integration)).
- **Apple Silicon**: runs on MPS with bounded caching of dequantized weights for unified memory.
- **Extensions and API**: a versioned extension API (`remi.ui` v1) with manifests, a Diagnostics page, and a test harness; a documented REST and WebSocket API (`/api/v2`); and [built-in extensions](docs/remi-webui/usage.md#built-in-extensions) such as ADetailer, ControlNet, Detail Daemon, and the Anima tools.

## Screenshots

| | |
| --- | --- |
| <img src="docs/images/readme/themes-en.webp" alt="The Generate view, half in the light theme and half in the dark theme"> | <img src="docs/images/readme/anima-en.webp" alt="The Anima panels of the Generate view"> |
| Light and dark themes, three resizable panes | Anima Remi Presets and model-specific panels |
| <img src="docs/images/readme/editor-en.webp" alt="The img2img image editor with an inpaint mask"> | <img src="docs/images/readme/gallery-en.webp" alt="The Gallery page"> |
| Image editor: masks, layers, selections | Gallery: boards, lineage, search, comparison |
| <img src="docs/images/readme/queue-en.webp" alt="The Queue page"> | <img src="docs/images/readme/phone-en.webp" alt="Three pages in the phone layout"> |
| Queue: live preview, priorities, pipelines, recipes | Phone layout: Generate, Gallery, Queue |

The [usage guide](docs/remi-webui/usage.md#the-remi-webui) describes every page.

## Installation

**Requirements**

- [Git](https://git-scm.com/downloads)
- [Python 3.13](https://www.python.org/downloads/), or [uv](https://docs.astral.sh/uv/) to provide it
- [Node.js](https://nodejs.org/) 22.18+ or 24.11+, to build the web interface on first launch
- An NVIDIA GPU or an Apple Silicon Mac; AMD GPUs are supported through the ROCm [Docker image](docker/README.md)

**Linux and macOS**

```bash
git clone --branch v0.1.0 https://github.com/beautifulrem/forge-neo-remi.git
cd forge-neo-remi
./webui.sh
```

**Windows**: clone the repository the same way, then run `webui-user.bat`.

Use the tag of the [latest release](https://github.com/beautifulrem/forge-neo-remi/releases/latest). `v0.1.0` is still in alpha. See the [changelog](CHANGELOG.md) for highlights. When you upgrade from `v0.0.1`, Remi saves a snapshot of your databases and settings. Restore that snapshot with the newer version before rolling back. [Updating and Rolling Back](docs/remi-webui/usage.md#updating-and-rolling-back) also covers Nightly builds and the `remi` development branch.

Backup listings and rotation skip unreadable or malformed snapshot manifests without deleting those folders.

The first launch creates a virtual environment, installs the Python dependencies, builds the web interface, and serves it at `http://127.0.0.1:7860/`. Put checkpoints, VAEs, and text encoders under `models/` (or point Remi at an existing installation with `--forge-ref-a1111-home`), then pick them in the model bar at the top of the page.

For a first Anima image, open **Anima Remi Presets** and apply **Official Base/Aesthetic — Safe (Recommended)**, or **Official Turbo** for Turbo checkpoints.

The usage guide covers [other install methods](docs/remi-webui/usage.md#quick-start) (uv, Docker, headless servers without Node.js), [launch options](docs/remi-webui/usage.md#launch-options), [where data is stored](docs/remi-webui/usage.md#where-data-is-stored), [remote access](docs/remi-webui/usage.md#security-and-remote-access), and [troubleshooting](docs/remi-webui/usage.md#troubleshooting).

## Supported Models

| Family | Notes |
| --- | --- |
| **Anima, Anima Edit** | 2B, 2.9B, and 3.8B (the 3.8B needs its extra text encoder; bf16, MXFP8 or GGUF, and v1 with its progressive adapter); LoRA and ControlNet-LLLite remapped across sizes; Control-LoRA and reference control-LoRA (Scribble+Canny); [Anima RGBA](https://huggingface.co/localai0301/Anima-RGBA) ([details](docs/remi-webui/usage.md#anima-29b-and-38b-checkpoints)) |
| **Qwen-Image, Qwen-Image 2.1, Qwen-Image Edit** | Base and 8-step Turbo; Edit 2509 and 2511 (up to 3 images; single files or Diffusers folders) and their Lightning LoRAs ([details](docs/remi-webui/usage.md#dit-families-controlnet-union--acceleration)); RGBA editing; `Qwen-Image-2.1-Fun-Controlnet-Union` |
| **FLUX.3, FLUX.2, FLUX.1 Kontext** | Multi-reference editing; layout boxes in JSON Builder |
| **FLUX.1 Fill, Depth, Canny** | Fill inpaints the img2img image and mask, and outpaints with Resize and Fill; Depth and Canny (full models, or the Depth / Canny LoRA on FLUX.1 [dev]) take a ControlNet unit's image with Model "None"; they load as single files, GGUF or Diffusers folders ([details](docs/remi-webui/usage.md#dit-families-controlnet-union--acceleration)) *(FLUX.1 [dev] Non-Commercial licence)* |
| **Z-Image, ERNIE-Image** | Z-Image Base and Turbo; ERNIE-Image 8B; `Z-Image-Turbo-Fun-Controlnet-Union` |
| **MOSS-Image, Kromoss** | Structured layouts in JSON Builder; 8-step DMD2 LoRA advice; official Color/Depth control and reference editing (**[Moss-Image] Reference Method**: `Disable` by default — `ai-toolkit` vision + latent, `Moss-Image-Edit` latent only, `Vision Only` vision only) |
| **Krea 2, Identity Edit** | Reference editing with an Edit LoRA (**[Krea2] Enable Reference**) |
| **Bria Fibo 2.0** | 8.1B Dev and 4-step Edit Turbo; VGL 2.0 JSON prompts *(weights are CC BY-NC 4.0, non-commercial only)* |
| **Bria FIBO, Fibo-Edit** | FIBO 1.0, 6-step FIBO 1.5 and 8-step Fibo-lite; Fibo-Edit 1.0 and 1.5 (base, 4-step Turbo) edit the img2img image, with an inpaint mask (**[FIBO Edit] Enable Reference**); 1.5 also takes ImageStitch references; Diffusers folders and single files; VGL JSON prompts *(weights are CC BY-NC 4.0, non-commercial only)* |
| **Stable Diffusion 3.5, SD3** | SD 3.5 Large, 4-step Large Turbo, 3.5 Medium (with its Skip Layer Guidance) and SD3 Medium; single files with or without bundled text encoders, separate `clip_l` / `clip_g` / `t5xxl` (fp16 or fp8, T5 optional), Diffusers folders, FP8 and GGUF *(Stability AI Community License)* |
| **Classic and video** | SD 1.x, SDXL and its variants, PiD 1.5, Mugen, Lumina Image 2, Chroma, Wan 2.2 14B (T2V / I2V; the 5B TI2V model is not supported) |

Models that are not supported yet, image and video, are listed in the [roadmap](ROADMAP.md).

**Formats and speed-ups**: Diffusers folders and single files, GGUF, FP8, INT8-ConvRot, NVFP4, and SVDQuant (launch with `--nunchaku`, which needs the CUDA 13.0 PyTorch: NVIDIA driver 580+); full-precision NVIDIA CUDA algorithmic acceleration across Anima, FLUX, Qwen-Image, MOSS-Image, Z-Image, and SDXL without weight quantization — lossless cross-step RoPE/text/cross-attention K/V caching and CUDA/Triton fused ops, Spectrum step forecasting (`Chebyshev`, `TaylorSeer`, `MagCache`, `TeaCache`, `FirstBlock`, `DeepCache` for SDXL, plus CPU-pinned feature history), Comfy-Kitchen Hadamard INT8 / SageAttention / Tensor Core Sparse Attention / 2D Spatial Radial Attention, asynchronous double-buffered flat-slab block prefetching on `--lowvram` partial offloads (40–75% lower peak VRAM vs. fully resident weights with 0.0000 MAE; fully resident models do not attach prefetch), and FasterCache adaptive unconditional CFG caching (opt-in via `REMI_ADAPTIVE_CFG_CACHE=1` on eligible CFG runs; `tools/perf/bench_accel_suite.py`); per-block `torch.compile` for Anima, MOSS-Image, Krea 2, FLUX.3, Qwen-Image 2.1, Z-Image, and ERNIE-Image. See [DiT families and acceleration](docs/remi-webui/usage.md#dit-families-controlnet-union--acceleration); download links are in the upstream [model guide](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models).

## Documentation

| Read | For |
| --- | --- |
| [Usage guide](docs/remi-webui/usage.md) | Every page, installation, updating and rolling back, launch options, data, shortcuts, migration, troubleshooting |
| [Anima generation guide](docs/remi-anima-generation-guide.zh-CN.md) (中文) | Presets, samplers, guidance, regional tools, LoRA scheduling, which options conflict |
| [API guide](docs/remi-webui/api.md) | REST `/api/v2`, WebSocket events, `/sdapi/v1`, examples |
| [Security](docs/remi-webui/security.md) · [Docker](docker/README.md) | Running on a network, login and TLS, NVIDIA and ROCm images |
| [Extension guide](docs/remi-webui/extension-guide.md) · [Architecture](docs/remi-webui/architecture.md) | Writing and porting extensions, how the server is built |
| [CHANGELOG](CHANGELOG.md) · [Releasing](docs/remi-webui/releasing.md) | What changed in each release; how releases and Nightlies are published |
| [All documentation](docs/remi-webui/README.md) | Full index, including testing and upstream sync |

## Contributing

Bug reports go to the [issue tracker](https://github.com/beautifulrem/forge-neo-remi/issues). Reproduce the bug on the latest release or the `remi` branch with third-party extensions disabled, and include the version line Remi prints at startup (also on **Settings → Server and models**, e.g. `0.1.0 (alpha), stable 1a2b3c4d5`), OS, GPU, Python and PyTorch versions, the model and its format, your launch options, and the console output. Report security problems privately as described in [SECURITY.md](SECURITY.md). Please don't send Remi issues or pull requests to the upstream projects.

To contribute code, read [CONTRIBUTING.md](CONTRIBUTING.md) and run `tools/check.sh` before opening a pull request.

## License and Acknowledgements

Remi is licensed under the [GNU AGPL-3.0](LICENSE). Bundled extensions and third-party model weights have their own licenses (Bria Fibo 2.0, for example, is CC BY-NC 4.0); the full list is in **Settings → Licenses** and [licensing.md](docs/remi-webui/licensing.md). If you run a modified copy as a network service, the AGPL requires you to offer its source: publish it and start Remi with `--source-url` pointing to it, so the link on the sign-in and Settings pages leads there.

Remi builds on the work of [AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui), [lllyasviel](https://github.com/lllyasviel/stable-diffusion-webui-forge), [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic), [ComfyUI](https://github.com/Comfy-Org/ComfyUI), and the authors of the bundled extensions.
