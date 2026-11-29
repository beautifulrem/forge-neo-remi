<div align="center">

# Forge Neo Remi

**A zero-node, conflict-safe AI image workbench built on Forge Neo — Anima-first, multi-DiT, and Gradio-free (FastAPI + React 19 SPA).**

[English](README.md) | [简体中文](README.zh-CN.md)

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Branch: remi](https://img.shields.io/badge/branch-remi-8A2BE2)](https://github.com/beautifulrem/forge-neo-remi/tree/remi)
[![Upstream: Forge Neo](https://img.shields.io/badge/upstream-Forge%20Neo-2ea44f)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)

<img src="docs/images/readme/hero-en.webp" alt="The Generate view of Forge Neo Remi with a generated Forge Remi logo" width="100%">

</div>

Forge Neo Remi is an independent downstream distribution of [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) (built on [Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) and [AUTOMATIC1111 WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui)). It replaces Gradio with a FastAPI + SQLite queue + React 19 SPA workbench, pairing declarative capability-driven controls (`remi.ui` v1) and composable non-node workflows with deep Anima and multi-DiT support for 8–24 GB consumer GPUs and Apple Silicon.

> [!IMPORTANT]
> Remi is an independent branch, not an official Forge Neo release. Legacy third-party Gradio extensions must be ported to `remi.ui` ([Migrating from the Gradio UI](docs/remi-webui/usage.md#migrating-from-the-gradio-ui)).

## Highlights

- **Gradio-free React 19 workbench**: Light/dark themes, phone layout, full keyboard control, reload-free EN / 简体中文 switching, `ModelCapability` panel gating, quantization badges, and one-click **Workflow Advice** fixes.
- **Composable workflows without node graphs**: Cross-model **Recipes** (conflict-checked parameter patches) and **Linear Pipelines** (`Prompt Upsample → Generate → Refine → Finish`) with content-addressed upstream stage caching.
- **End-to-end creative loop**: **Gallery Boards**, **Asset Lineage**, side-by-side pixel + **Parameter Diff**, RGBA 4-backdrop lightbox (`B`), model-aware **Reference Images**, **Canvas In-Place Staging**, **Prompt Upsampler (PUP)**, and **JSON Builder** (MOSS-Image, FLUX.3, Fibo 2.0 VGL).
- **Anima-first & conflict-safe**: Full 2B / 2.9B / 3.8B support (28/40/52 blocks + native `qwen35_4b` connector), cross-depth LoRA & ControlNet-LLLite remapping, Control-LoRA, native samplers/guidance, and **Anima Remi Presets** with pre-sampling conflict locking ([Anima integration](docs/remi-webui/usage.md#anima-integration)).
- **Apple Silicon & preview workers**: Bounded MPS dequantized-weight caching, unified-memory awareness, `tools/perf/bench_inference.py` benchmarks, plus preview `--worker-process` / `--worker-gpus` / `--worker-mlx` monitors (queue execution remains in-process).
- **Extension API v1 & batteries included**: Versioned `remi.ui` (`REMI_API_VERSION = "1.0"`), manifests, Diagnostics, `remi.testing`, and curated [built-in extensions](docs/remi-webui/usage.md#built-in-extensions).

## Screenshots

| | |
| --- | --- |
| <img src="docs/images/readme/themes-en.webp" alt="The Generate view, half in the light theme and half in the dark theme"> | <img src="docs/images/readme/anima-en.webp" alt="The Anima panels of the Generate view"> |
| Light and dark themes, three resizable panes | Anima Remi Presets and capability-gated panels |
| <img src="docs/images/readme/editor-en.webp" alt="The img2img image editor with an inpaint mask"> | <img src="docs/images/readme/gallery-en.webp" alt="The Gallery page"> |
| Image editor: masks, layers, selections, in-place staging | Gallery: boards, lineage, search, stars, parameter diff |
| <img src="docs/images/readme/queue-en.webp" alt="The Queue page"> | <img src="docs/images/readme/phone-en.webp" alt="Three pages in the phone layout"> |
| Queue: live preview, priorities, linear pipelines & recipes | Phone layouts: Generate, Gallery, and Queue |

See the [usage guide](docs/remi-webui/usage.md#the-remi-webui) for every page.

## Quick Start

**Requirements:** [Git](https://git-scm.com/downloads), [Python 3.13](https://www.python.org/downloads/) or [uv](https://docs.astral.sh/uv/), a PyTorch device (NVIDIA GPU or Apple Silicon MPS), and [Node.js](https://nodejs.org/) 22.18+ or 24.11+ to build the frontend.

```bash
git clone --branch remi https://github.com/beautifulrem/forge-neo-remi.git forge-neo-remi
cd forge-neo-remi
./webui.sh          # Linux / macOS (Windows: webui-user.bat)
```

First launch installs Python dependencies, builds `webui/dist`, and serves `http://127.0.0.1:7860/`. Place checkpoints, VAEs, and text encoders under `models/` and select them in the model bar. For a first Anima run, open **Anima Remi Presets** and apply **Official Base/Aesthetic — Safe (Recommended)** (or **Official Turbo** for Turbo checkpoints).

Detailed setup ([`uv`, headless/no-Node, Docker](docs/remi-webui/usage.md#quick-start)), [launch options](docs/remi-webui/usage.md#launch-options), [data layout](docs/remi-webui/usage.md#where-data-is-stored), [shortcuts](docs/remi-webui/usage.md#keyboard-shortcuts), [remote access](docs/remi-webui/usage.md#security-and-remote-access), and [troubleshooting](docs/remi-webui/usage.md#troubleshooting) are in the usage guide.

## Supported Models

| Family | Capabilities & Formats |
| --- | --- |
| **Anima & Anima Edit** | 2B / 2.9B / 3.8B (28/40/52 blocks + `qwen35_4b` connector), cross-depth LoRA & ControlNet-LLLite remapping, Control-LoRA, [Anima RGBA](https://huggingface.co/localai0301/Anima-RGBA) ([details](docs/remi-webui/usage.md#anima-29b-and-38b-checkpoints)) |
| **Qwen-Image / 2.1 / Edit** | Base & 8-step Turbo, Diffusers/FP8/INT8-ConvRot/GGUF, prefix KV cache, RGBA editing, `Qwen-Image-2.1-Fun-Controlnet-Union`, per-block compile & Spectrum |
| **FLUX.3 / FLUX.2 / Kontext** | Multi-reference editing (`ref_image_{i}`), single-file/Diffusers/FP8/INT8/GGUF, multimodal PUP, JSON Builder BBox |
| **Z-Image & ERNIE-Image** | Base/Turbo/Omni/Edit & ERNIE 8B (Apache 2.0); Diffusers/sharded loading, quantization guards, text/RoPE cache, `Z-Image-Turbo-Fun-Controlnet-Union` |
| **MOSS-Image / Kromoss** | Structured Layout in JSON Builder and 8-step DMD2 LoRA workflow advice |
| **Krea 2 & Identity Edit** | Step-invariant conditioning/reference/RoPE cache, SLG hook, Spectrum seam |
| **Bria Fibo 2.0** | 8.1B Dev & 4-step Edit Turbo, VGL 2.0 JSON mode in JSON Builder & PUP *(weights are CC BY-NC 4.0, non-commercial only)* |
| **Classic & Video** | SD 1.x, SDXL variants, PiD 1.5, Mugen, Lumina Image 2, Chroma, Wan 2.2 |
| **Quantization & Speed** | GGUF (Triton K-quant), FP8 (incl. Anima scaled), INT8-ConvRot, NVFP4, SVDQuant, per-block `torch.compile`, Spectrum (Chebyshev / TaylorSeer / MagCache) |

See [DiT families & acceleration](docs/remi-webui/usage.md#dit-families-controlnet-union--acceleration) and the upstream [model download guide](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models).

## Documentation

| Guide | Covers |
| --- | --- |
| [Usage Guide](docs/remi-webui/usage.md) · [Documentation Index](docs/remi-webui/README.md) | Every page, install, launch flags, data, shortcuts, migration, troubleshooting |
| [Anima Generation Guide](docs/remi-anima-generation-guide.zh-CN.md) (zh-CN) | Presets, samplers, guidance, spatial tools, LoRA scheduling, conflict rules |
| [API Guide](docs/remi-webui/api.md) · [Security](docs/remi-webui/security.md) · [Docker](docker/README.md) | REST `/api/v2`, WebSocket, `/sdapi/v1`, threat model, NVIDIA/ROCm containers |
| [Extension Guide](docs/remi-webui/extension-guide.md) · [Architecture](docs/remi-webui/architecture.md) · [Anima Seams](docs/remi-architecture-notes.md) | `remi.ui` v1, manifests, `remi.testing`, backend layers, runtime hooks |
| [Runtime Lineage](docs/remi-webui/upstream-absorption.md) · [Divergence Audit](docs/remi-webui/upstream-pr-candidates.md) | Neo decoupling map, pinning-test budget, refactoring priorities |
| [Inference Benchmarks](docs/research/inference-performance.md) · [UI Performance](docs/research/ui-performance.md) | Cross-platform CUDA/MPS/CPU benchmarks and SPA metrics |
| [Roadmap](docs/research/roadmap-2026-q4.zh-CN.md) · [Competitive Research](docs/research/competitive-and-architecture-research-2026-11.zh-CN.md) · [Anima Research](docs/research/anima-generation-optimizations.md) | Strategy, architecture audit, and Anima optimization notes |

Upstream references: [Forge Neo Wiki](https://github.com/Haoming02/sd-webui-forge-classic/wiki) · [Model downloads](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models) · [Inference references](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Inference-References)

## Contributing & Issues

Reproduce bugs on the current `remi` branch with third-party extensions disabled, and report them on the [Remi issue tracker](https://github.com/beautifulrem/forge-neo-remi/issues) with your commit hash, OS/GPU/Python/PyTorch versions, model/quantization, launch flags, and traceback or console output. Do **not** file Remi issues or PRs against upstream repositories.

For PRs: declare model behavior via `ModelCapability` / `remi.ui`, register shared-origin runtime fixes in `tools/upstream_forks.py` (`python tools/upstream_forks.py budget`), keep tracked CRLF endings (`tools/check_line_endings.py`), and run `tools/check.sh`.

## Acknowledgements & License

Remi builds on [AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui), [lllyasviel](https://github.com/lllyasviel/stable-diffusion-webui-forge), [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic), [ComfyUI](https://github.com/Comfy-Org/ComfyUI), and bundled extension authors. Third-party notices live in **Settings → Licenses** (`THIRD-PARTY-NOTICES.txt`).

Licensed under [GNU AGPL-3.0](LICENSE); bundled extensions and third-party model weights (e.g., Bria Fibo 2.0 under CC BY-NC 4.0) carry their own licenses. Under AGPL-3.0 §13, the UI links to the running server's source from Sign In and Settings — if you serve a modified build over a network, publish your source and pass `--source-url`. See [docs/remi-webui/licensing.md](docs/remi-webui/licensing.md).
