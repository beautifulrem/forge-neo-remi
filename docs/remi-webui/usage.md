# Using Forge Neo Remi

[English](usage.md) | [简体中文](usage.zh-CN.md)

Complete user reference for the Remi WebUI, Anima & DiT features, installation, launch flags, data paths, shortcuts, migration, security, and troubleshooting. See the [project README](../../README.md) for a quick overview and [README.md](README.md) for all docs.

**Contents:** [The Remi WebUI](#the-remi-webui) · [Anima Integration](#anima-integration) · [Quick Start](#quick-start) · [Launch Options](#launch-options) · [Where Data Is Stored](#where-data-is-stored) · [Keyboard Shortcuts](#keyboard-shortcuts) · [Migrating from the Gradio UI](#migrating-from-the-gradio-ui) · [Built-in Extensions](#built-in-extensions) · [Security and Remote Access](#security-and-remote-access) · [Troubleshooting](#troubleshooting) · [Compatibility Notes](#compatibility-notes)

## The Remi WebUI

The React SPA (`webui/`) communicates solely over [`/api/v2`](api.md) and WebSocket (live progress & previews); the server never renders HTML. With `--api`, the same server also exposes A1111-compatible `/sdapi/v1` (interactive docs at `/docs`).

| Surface / Page | What It Does |
| --- | --- |
| **Shell & Header** | Slim nav rail (bottom bar on phones), **model bar** (UI preset, checkpoint with auto-detected `Diffusers`/`GGUF`/`INT8-ConvRot`/`NVFP4`/`SVDQuant`/`FP8`/`Turbo`/`RGBA`/`Control` badges, VAE/text encoders, Diffusion in Low Bits), **worker pill**, pinned ⚡ quick settings, **Networks** button, **command palette** (`Ctrl/⌘+K`), connection dot, and **Appearance** menu (light/dark/system, density, accent, EN/zh-CN). |
| **Generate** | Unified `txt2img` / `img2img` workspace with 3 resizable panes: **Parameters** (run controls, **Recipes** picker, one-click **Workflow Advice** chips, syntax-highlighted prompt editor with tag completion, token count, styles, **Prompt Upsampler (PUP)** with reference/BBox + diff preview, and `ModelCapability`-gated extension panels with modified-only filter & per-dot reset), **Stage** (live preview, actions, model-aware **Reference Images** slot badges `<image_1>`/`ref_image_0`/`ref_0`, and the `img2img` **image editor** with layers, masks, selections, pressure, and **in-place Staging** for 1–4 inpaint candidates), and **History** (virtualized strip + lightbox with zoom, tile preview, and **RGBA 4-backdrop** switcher `B`). Drop any image on the prompt to parse parameters. |
| **Extras & PNG Info** | **Extras**: single/batch/folder/video upscaling and postprocessing with before/after slider. **PNG Info**: inspect PNG/EXIF/text chunks and send parameters or images to any page. |
| **Gallery** | Indexed browser for output folders: search prompt/filename/model; filter by form, folder, model, **Boards**, date, stars; bulk star/board/send-to-reference/zip/delete; **Compare two** (pixel slider + structured **Parameter Diff** with copy-to-form); **asset lineage** drawer; RGBA backdrop switch; reveal in file manager; newest-first lists show new outputs without reloading every page. |
| **Networks** | Full page or drawer (`Alt+N`) for LoRA/LyCORIS, embeddings, checkpoints, VAE, and text encoders: folder tree, preset compatibility filter, image/video previews, user metadata editor (activation text, preferred weight, checkpoint's preferred VAE/text encoders), and rescan refresh. Copying a random prompt from training tags reports an error if the browser denies clipboard access. Training numbers outside the supported numeric range are omitted from the summary. |
| **Queue** | Live job preview, reorderable queue (priorities, edit, duplicate, pause/resume), searchable job history, **Linear Multi-Stage Pipelines** (`Prompt Upsample → Generate → Refine → Finish` with upstream stage caching and a cache preview for the selected run: **Run pipeline** reruns the open run, **New run** detaches the same stages into a fresh run, and **Run from stage N** forces the suffix past the cache — cache counts the server did not confirm carry an **Estimate** prefix; generation stages on a worker pool intentionally never consult the cache), **Recipes** library, and Agent Scheduler / Prompt Queue import. Queue-status polling during an outage does not clear newer progress after reconnecting. If every expected main output fails the job fails; a partial save keeps the usable outputs with warnings and a forever job stops re-queueing — after an index failure, refreshing the outputs rediscovers files already written to the output folders. Separately, `GET /api/v2/queue/storage` and `queue.storage_pending` identify jobs retrying their terminal database write after a store failure, not inference. |
| **Settings** | Virtualized searchable settings (`changed`/`unsaved`/`pinned` filters, A1111 `config.json` import/export) plus server tools (Reload UI, restart, unload/reload model, memory weights, hash checkpoints, system info, licenses & `THIRD-PARTY-NOTICES.txt`). Invalid types/choices in `config.json` reset to defaults on startup with a log warning; out-of-range numbers clamp in Remi while preserving stored values. |
| **Extensions** | Enable/disable/update/uninstall, **Diagnostics** (`remi-extension.json` status, load times, hook/action errors, worker health), searchable index (default: third-party [Forge Neo index](https://github.com/eduardoabreu81/forge-neo-extensions); verify before installing), git URL install, and config backups. |
| **Tool Pages** | Core **Checkpoint Merger** page, plus extension pages **JoyCaption** (single/folder captioning), **Prompt Workshop**, and **JSON Builder** (canvas box editor for **MOSS-Image Layout**, **FLUX.3 BBox**, and **Bria Fibo 2.0 VGL 2.0** with CC BY-NC 4.0 notice, field editor, reference guide image, and bidirectional txt2img/img2img sync). |
| **Prompt Tools** | Under every prompt: reorderable tag chips, quick tag groups, history, favorites, optional translation provider, and LLM "Write a prompt" (OpenAI-compatible). Nothing is sent externally until you configure a provider. |

**Interrupted batches.** With **Save Interrupted Images** (`save_incomplete_images`) off, the gallery keeps completed samples with their masks and generation details. Ordinary grids use the retained images. If **Automatically save every generated image grid** is on, the same grid goes to the configured grid folder. Prompt Matrix normally omits the annotated grid if any combination is missing. Enabling **Save Interrupted Images** keeps a partial grid when the labels still fit. For example, three of four combinations fit a 2×2 grid with one empty cell.

## Anima Integration

| Area | Capabilities |
| --- | --- |
| Sampling | Beta57, Flow Euler, UniPC2, PC3, SPEED (experimental half-res early steps; switch sigma in Settings), ER SDE, Dynamic Shift |
| Guidance | NAG, Momentum Guidance, Skimmed CFG, SMC, CFG-Zero*, APG, TCFG, FDG, DCW, CNS, CFG active range (model-time fractions via `percent_to_sigma`, skips negative pass outside window when unused), CLIP Modulation (auto-downloads pinned adapter + CLIP-L on first use, or local files) |
| Spatial & Diversity | Regional Conditioning, FreeFuse multi-LoRA routing, Artist Scheduled Mixer, DAVE (early-step DC attenuation), Cross-Attention Boost |
| LoRA & Reliability | Layer weights, stage scheduling, cross-depth 2B/2.9B/3.8B remapping, prompt rescaling, conflict resolver, Hires Guard, safe fallbacks |
| Acceleration & Low-bit | Spectrum forecasting, per-block `torch.compile` (symbolic sizes from the first call: a size gets the same graph in any job order; a few percent faster; Anima images differ slightly from eager, with the same composition and the same accuracy against an fp32 reference, because compiled kernels round bf16 element-wise math differently), `float8-e4m3fn (scaled)`, `int8 (ConvRot)` (CUDA 13 or `--enable-triton-backend`, SM 8.0+) |

Read the [Remi Anima generation and parameter guide](../remi-anima-generation-guide.zh-CN.md) before stacking experimental methods.

### Anima 2.9B and 3.8B checkpoints

Remi auto-detects 2B (28 blocks), 2.9B (40), and 3.8B (52) DiT depths. Layer Weight, Stage Scheduler block ranges, and FreeFuse collect blocks remain indexed on the 28-block layout across deeper models.

| Model | Files | Preset |
| --- | --- | --- |
| Anima 2B (preview, base, aesthetic, turbo) | Checkpoint in `models/Stable-diffusion`; `qwen_image_vae` + `qwen_3_06b_base` as VAE / Text Encoder | Anima presets |
| [Anima-2.9B](https://huggingface.co/Gazingstars123/Anima-2.9B) preview-v1 | Same modules | Anima-2.9B (Euler, SGM Uniform, 30 steps, CFG 4) |
| [Anima-3.8B](https://huggingface.co/lylogummy/Anima-3.8B) v1.1 (bf16, [MXFP8](https://huggingface.co/kefallrain/Anima-3.8B-v1.1-MXFP8), GGUF) | Same modules **plus `qwen35_4b.safetensors`** in `models/text_encoder` (3rd module) | Anima-3.8B (Res Multistep, Beta, 32 steps, CFG 5) |
| Anima-3.8B v1 (`Anima-3.8B.safetensors`) + v1 progressive adapter | Same modules plus `qwen35_4b` **and `Anima-3.8B-expanded_adapter.safetensors`** in `models/text_encoder` (4th module); without the adapter the v1 DiT runs as a plain 52-block Anima | Anima-3.8B |

- **Anima-3.8B Semantic Connector:** Runs natively with `qwen35_4b` FP8 hidden states (layers 7, 15, 23, 31) recomputing conditioning per step. Missing `qwen35_4b` stops generation with an explicit error. By default the negative prompt uses Anima's encoder only (toggle **Settings → Stable Diffusion → [Anima 3.8B] Semantic connector for the negative prompt** to route it through the connector). Regional/Artist extra prompts use Anima's encoder only.
- **Anima-3.8B v1 progressive adapter:** The separate `Anima-3.8B-expanded_adapter.safetensors` (v1's quality anchor: the four Qwen3.5 layers mixed and cross-attended into the Anima conditioning, the same at every step) loads as a VAE / Text Encoder module beside the v1 DiT and runs at its trained strength 1.0 (there is no strength control). v1.1 bundles its own connector, so the adapter is ignored beside it with a warning; beside a 28- or 40-block model it is applied with a warning, since it was trained on the 52-block DiT.
- **Anima-3.8B MXFP8 and GGUF:** MXFP8 checkpoints (`comfy_quant` per layer, the connector kept in bf16) run native MXFP8 matmuls on Blackwell (RTX 50 / B200) and dequantize per layer on other GPUs and the CPU (on MPS the FP8 weights dequantize through the CPU where MPS cannot cast them). GGUF 3.8B files in city96's ComfyUI-GGUF layout (arch `cosmos`, connector included) load like other GGUF checkpoints; the DiT and the text encoder each keep their own copy of the LLM adapter.
- **Cross-depth LoRA remapping:** Auto-remapped across 28/40/52 depths (`Lora remap: name: 28→40` in infotext); override auto-detection with `<lora:name:1:src=40>`. Control inserted blocks via **Settings → Extra Networks → Anima LoRA on a deeper model: inserted blocks** (`copy` default or `skip`). Unplaceable LoRAs emit job warnings; LLM-adapter LoRAs also apply to 3.8B's connector adapter.
- **Anima Control:** Lists only Anima-compatible ControlNet-LLLite (cross-depth remapped) and **Control-LoRA** (e.g. [Anima-Control-Pose](https://huggingface.co/Claquasse/Anima-Control-Pose), `anima_pose_preview2.safetensors` in `models/ControlNet`, non-commercial weights). Feed a thin COCO skeleton with face/hand dots on black; works best near 1024 px with weight 1.0–1.5 (its bundled LoRA applies at 1.0 across the full pass). The **reference control-LoRA** [Anima Scribble+Canny Variable Control LoRA](https://huggingface.co/CabalResearch/Anima-Canny-Scribble-Adjustable-Control-LoRA) also goes in `models/ControlNet`: the unit's control image (canny, scribble or a blend) is stacked as a reference frame and the weight gates its attention like Cosmos-Reference's `kv_gating` (1.0 as trained, below 1 weaker, up to 3 stronger); its LoRA applies at 1.0. Do not load it as a LoRA in the prompt as well.

### DiT Families, ControlNet-Union & Acceleration

- **`Fun-Controlnet-Union` (`DiTControlPatch`):** Single-file zero-gated `control_blocks` for **Qwen-Image-2.1-Fun-Controlnet-Union** (16 even layers, 64/129-ch) and **Z-Image-Turbo-Fun-Controlnet-Union** (16/33-ch), auto-filtered by loaded DiT family. In img2img a union unit turns Qwen-Image-2.1's **Enable Reference** off for that job, and the job says so: with the img2img image as an edit reference the job was an edit that the control map and the inpaint prompt could not steer (VideoX-Fun's control pipelines never show the image to the text encoder). In inpaint, a union unit with no image of its own and the preprocessor **None** is VideoX-Fun's pure inpaint: the masked image and the mask, no control map (it used to take the whole img2img image as its control map and redraw what the mask covered); give the unit its own image to add a control map. A union unit reads the inpaint mask as VideoX-Fun does: cut at half and taken to the latent grid without blending, so a mask edge that does not fall on the 8-pixel grid no longer gives the model a column marked as kept whose pixels were already greyed out. Without inpaint, a Z-Image 2.x union unit fills its inpaint channels with a whole-masked mid-grey image, as VideoX-Fun's Z-Image control examples and ComfyUI do (it used to leave them zero, an input the model was not trained on; the unit's input now matches VideoX-Fun's). Units that name the same model file share one copy of its weights (each keeps its own weight, start and end), so a second unit costs no second load or second copy in memory.
- **Qwen-Image-Edit 2509 & 2511:** a single file whose name contains `qwen` and `edit` (Comfy-Org bf16 / FP8 / fp8mixed, GGUF, Nunchaku SVDQuant, lightx2v's FP8 Lightning merges) with `qwen_2.5_vl_7b` + `qwen_image_vae` as modules, or the Diffusers folder `Qwen/Qwen-Image-Edit-2509` / `Qwen/Qwen-Image-Edit-2511` with no modules. The img2img image is Picture 1 and ImageStitch adds up to two more, with 2509 as with 2511. The prompt ("Picture 1: …"), the image sizes (384×384 pixels' area for the text encoder, 1024×1024's for the reference latents), the negative prompt (it sees the images too) and the true-CFG rescale at CFG > 1 follow diffusers' `QwenImageEditPlusPipeline`. With the same noise and schedule at 1024×1024, on our base seed, Remi's image (from the folder) differs from that pipeline's by a mean of 0.6 to 2.4 levels out of 255 (2509 and 2511; 1, 8 and 40 steps; CFG 1 and 4), 0.5 to 2.2 against the pipeline with its text encoder in float32 as Remi runs it; Comfy-Org's FP8 files, GGUF Q8, lightx2v's merge and the Nunchaku files stay within 0.5 to 4.7 levels of Remi's bf16 image. Some seeds sit where a small difference changes the layout, in diffusers too (encoding its prompt in float32 moves those images by 15 to 42 levels): on our 768×768 test both engines frame the scene closer on some seeds and wider on others, and on one seed they take opposite framings. Whether all three pictures end up in the result depends on the prompt and the seed, in diffusers as in Remi: with the bakery as Picture 1 and the 8-step LoRA, both return the bakery alone on our base seed and the woman holding the teapot on the next two (2509 and 2511); over eight 2511 seeds both put her in front of the bakery on some and inside a shop on others, and they choose differently on two of them. 2511 embeds its reference images at timestep 0, as ComfyUI and diffusers do: Remi recognises it by the `__index_timestep_zero__` key of Comfy-Org and GGUF files (such a file loads as an edit model whatever its name), by `zero_cond_t` in a Nunchaku file's metadata or a folder's config, otherwise by `2511` in the file name. **Settings → [Qwen-Image-Edit] Reference Timestep** overrides that choice for any edit file. **Settings → [Qwen-Image] Shift** is μ as ComfyUI's model sampling takes it (the sigmas are shifted by e^μ); its default 1.15 (e^1.15 ≈ 3.16) is close to the Lightning LoRAs' schedule (shift 3, μ = ln 3 ≈ 1.10). Qwen-Image text-to-image follows diffusers' `QwenImagePipeline` the same way (rope positions, true-CFG rescale): 0.9 to 6.0 levels at 1024×1024 and 1328×1328 over three seeds (1 and 20 steps, CFG 1 and 4). Recipe: 40 steps, CFG 4; with the 8-step [Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) or merge, 8 steps, CFG 1.
- **Z-Image & ERNIE-Image:** Diffusers/sharded directory loading, sensitive-layer quantization guards, cross-step text/RoPE caching, per-block `torch.compile`, and Spectrum seams.
- **Bria FIBO & Fibo-Edit (v1):** FIBO 1.0, FIBO 1.5, Fibo-lite, Fibo-Edit 1.0 and Fibo-Edit 1.5 (base, Turbo) load from Diffusers folders or single files. The release is recognised from its weights (bf16/fp16), whatever the file is called; FP8 and GGUF files fall back to the name. Fibo-Edit edits the img2img image (with an inpaint mask) while **[FIBO Edit] Enable Reference** is on; Fibo-Edit 1.5 also takes up to 4 ImageStitch references, Fibo-Edit 1.0 one *(CC BY-NC 4.0 non-commercial weights)*.
- **Stable Diffusion 3 / 3.5:** SD 3.5 Large, Large Turbo, 3.5 Medium and SD3 Medium load from single files (the official ones carry the DiT and VAE; Comfy-Org's also bundle the text encoders), Diffusers folders, FP8 (scaled) and GGUF. A file without text encoders needs `clip_l` and `clip_g` picked in **VAE / Text Encoder**; `t5xxl` (fp16 or fp8) is optional, and without it its tokens are zeros, as the model was trained to run without it (Diffusers does the same). The release is told from the weights (Large Turbo from its `modelspec.architecture` or name) and the model-card recipe is advised: Large 28 steps CFG 3.5, Medium 40 steps CFG 4.5, Large Turbo 4 steps CFG 1, SD3 Medium 28 steps CFG 7, all at shift 3 (the **SD3** preset is Euler / SGM Uniform, 28 steps, CFG 3.5; an `/sdapi/v1` request without `distilled_cfg_scale` also runs at shift 3). SD 3.5 Medium runs Stability's Skip Layer Guidance (blocks 7-9, scale 2.5, 1-20 % of the steps) while **[SD 3.5 Medium] Enable Skip Layer Guidance** is on and CFG is above 1. In img2img the shift-3 schedule keeps the input longer than SD 1.5 / SDXL do: **Denoising strength** 0.8 starts at sigma 0.93 and still keeps the photo's composition and colours (as Diffusers' `StableDiffusion3Img2ImgPipeline` does), 0.9 starts to re-lay the scene and 0.95 restyles it (measured on SD 3.5 Medium). Diffusers / PEFT, OneTrainer, ai-toolkit and LyCORIS LoRAs apply, text-encoder parts included *(Stability AI Community License: free under $1M annual revenue)*.
- **Krea 2 references:** with **[Krea2] Enable Reference** on, the img2img image and ImageStitch references join the sequence as the [comfyui-krea2edit](https://github.com/lbouaraba/comfyui-krea2edit) v2 nodes do (`Krea2 ref boost`, placement, fit, grounding). Load an Edit LoRA (Krea 2 General Edit or Identity Edit) for edits: without one, Krea 2 Turbo reproduces the reference and ignores the instruction, in ComfyUI with those nodes too.
- **MOSS-Image / Kromoss references & control:** **Settings → [Moss-Image] Reference Method** picks how a reference image reaches the DiT: `Disable` (the default), `ai-toolkit` (Qwen3.5 vision tokens + VAE ref latents; Edit-HQ v3/v5), `Moss-Image-Edit` (VAE ref latents only, so it also works with smaller text encoders), or `Vision Only` (Qwen3.5 vision without VAE latents; CharRef). The vision modes need the Qwen3.5-9B vision weights; **[Moss-Image] Vision Size** is the references' longest side into it (default 384 = Edit-HQ v3 / ai-toolkit; 512 = Edit-HQ v5 / CharRef). **[Moss-Image] Reference Strength** log-scales the attention the generated rows give the reference keys: 1 is the neutral fast path (no bias added), below 1 loosens the layout lock, above 1 tightens identity, and 0 strongly attenuates the reference keys for generated rows (the log-bias uses a 1e-4 floor, not a hard mask). **[Moss-Image] Cache Reference KV** (on by default) precomputes the reference K/V once per generation; turning it off runs full joint self-attention, which can change semantics — some Edit/CharRef LoRAs were trained that way. **[Moss-Image] Pass Vision to Negative Prompt** (vision modes only, when the negative branch is actually encoded, typically CFG > 1) really encodes the references into the negative prompt, so CFG steers the edit delta instead of pushing away from the subject. The official Color/Depth Control (`moss_image_color_depth_control.safetensors`) loads as a ControlNet unit on the widened concat path (256 extra `video_embedder` input channels).
- **Bria Fibo 2.0 & MOSS-Image / Kromoss:** VGL 2.0 structured JSON in JSON Builder & PUP + 4-step Edit Turbo advice for Fibo 2.0 *(CC BY-NC 4.0 non-commercial weights)*; Layout JSON + 8-step DMD2 LoRA advice (`steps=8, cfg=1.0`) for MOSS-Image / Kromoss.
- **SVDQuant (Nunchaku):** 4-bit `svdq-int4_*` / `svdq-fp4_*` Flux.1, Qwen-Image and Z-Image checkpoints (launch with `--nunchaku`). FP4 files need an RTX 50-series or RTX PRO 6000 Blackwell GPU (sm_120/121); other NVIDIA GPUs run the INT4 files, and the wrong one is refused by name (the job's error says why; `/sdapi/v1` answers `422` with the reason). On RTX 50-series GPUs use the FP4 files: an INT4 Flux file is refused there (Nunchaku's Flux engine rejects it), and INT4 Z-Image / Qwen-Image files run but slower (RTX PRO 6000: Z-Image 1.7 instead of 9.4 it/s, Qwen-Image 1.73 instead of 1.01 s/it). Nunchaku's kernels sum part of each layer in a different order on every run, so the same seed used to give a slightly different image each time; **Settings → Nunchaku → Repeatable results** (**Auto** by default) sums it in a fixed order for Z-Image and Qwen-Image, at a cost of up to about 9% per step on Qwen-Image (L4, INT4: 4.93 to 5.25 s/it; RTX PRO 6000, FP4: 0.93 to 1.01 s/it) and within run-to-run noise on Z-Image; **Off** gives the last bit of speed. Flux repeats on Nunchaku's Python transformer, with LoRA, Kontext, ControlNet, CPU offload and the cache as before (**Use Pinned Memory** and **Blocks on GPU** apply to it too). Auto runs it where it is the faster engine, **CPU Offload** with **Use Pinned Memory** (L4, INT4, 1024²: 836 ms a step against 1277 ms on the C++ engine, which has no Use Pinned Memory setting of its own; through the WebUI, 20 steps: 0.81 against 1.24 to 1.28 s/it); elsewhere Auto keeps Flux on the C++ engine, whose sums are out of reach, so Flux varies slightly between runs. **On** runs the Python transformer everywhere, which costs more elsewhere (one step at 1024² with the model on the GPU: L4, INT4, 689 to 807 ms, through the WebUI 0.685 to 0.769 s/it; RTX PRO 6000, FP4, 131 to 150 ms; CPU offload from pageable memory: L4 1277 to 1558 ms, RTX PRO 6000 0.228 to 0.292 s/it). The infotext's `Nunchaku` entry names what ran: `C++ engine`, `Python (repeatable)` or `Python`. SVDQuant Qwen-Image output follows Nunchaku's own pipeline: on one fixed input Remi's transformer is no farther from the bf16 model than Nunchaku's. A LoRA on a plain SVDQuant Qwen-Image file reaches the attention q / k / v layers at its full strength (before, those layers got a third of it). The Qwen-Image-Lightning LoRA on a plain file now follows the bf16 model with the LoRA about as closely as Nunchaku's pre-fused Lightning files (`svdq-*_r32-qwen-image-lightningv1.0-4steps`): A100, INT4, 4 steps, first-step error 0.25 against 0.24, each averaged over six runs (before the fix, on an L4: 0.28 against 0.23).
- **Spectrum & Apple Silicon MPS:** Spectrum forecasts the model on skipped steps, so the image is close to, not the same as, the one without it: with the default 10 warmup steps (Anima base, 30 steps, CFG 4, A100) about 1.35x faster at 23-26 dB PSNR, same pose, outfit and composition (details such as a collar or a hair tie can change); fewer warmup steps (upstream's 6) is about 1.44x but changed pose and outfit (12-19 dB). Opt-in **TaylorSeer** and **MagCache** modes alongside default **Chebyshev**; bounded MPS dequantized-weight caching (`backend/operations_mixed_precision.py`) and unified-memory budgets (`backend/memory_management.py`). Benchmark with `python tools/perf/bench_inference.py --synthetic` (or `--real` against a running server; `--help` lists the options).
- **FLUX.1 Fill, Depth & Canny [dev]:** These FLUX.1 [dev] models take extra latent channels next to the noise (`backend/nn/flux_tools.py`). **Fill** inpaints the img2img Inpaint image and mask (Denoising strength 1.0; official recipe Distilled CFG 30, 50 steps); to outpaint, set Resize mode **Resize and Fill** and a larger Width / Height: the border it adds joins the mask (with or without a drawn mask; *Inpaint not masked* inverts both), so Fill paints the new area. Over the API, send the same `resize_mode: 2`, or a padded image with a mask over the new border (`init_images` + `mask`). **Depth** and **Canny** (the full models, or FLUX.1 [dev] with `<lora:flux1-depth-dev-lora:0.85>` / `<lora:flux1-canny-dev-lora:0.85>`) take their control image from a ControlNet unit whose Model is **None**: pick the `depth_anything_v2` or `canny` preprocessor, or preprocessor **None** for a ready map. The unit's Control Weight and Starting / Ending Control Step have no effect. If the loaded model takes no control image (FLUX.1 [dev] without the LoRA), the unit is skipped: its `ControlNet N` entry leaves the generation info, and a note there (and in a `/api/v2/jobs` job's `warnings`) says what to load. Recipes: Depth Distilled CFG 10 with 30 steps, Canny 30 with 50 steps; the generation info notes a far-off Distilled CFG. Single files, GGUF, and Diffusers folders (BFL's `FLUX.1-Fill-dev` / `-Depth-dev` / `-Canny-dev` repos, or their `transformer` folder) load, a folder giving the same image as its single file; Nunchaku SVDQ FLUX.1 [dev] takes the Depth / Canny LoRA too *(FLUX.1 [dev] Non-Commercial licence)*.
- **Spectrum & Apple Silicon MPS:** Opt-in **TaylorSeer** and **MagCache** modes alongside default **Chebyshev**; bounded MPS dequantized-weight caching (`backend/operations_mixed_precision.py`) and unified-memory budgets (`backend/memory_management.py`). Benchmark with `python tools/perf/bench_inference.py --synthetic` (or `--real` against a running server; `--help` lists the options).

## Quick Start

### Requirements

- [Git](https://git-scm.com/downloads)
- [Python 3.13](https://www.python.org/downloads/) or [uv](https://docs.astral.sh/uv/)
- A supported PyTorch device (NVIDIA GPU is most widely tested; Apple Silicon works via MPS)
- For the web interface: [Node.js](https://nodejs.org/) 22.18+ or 24.11+ (needed once per update; see [The web interface build](#the-web-interface-build)). Uses installed `pnpm`, or runs it through Corepack (bundled with Node.js 24 and earlier) or `npx`.
- Optional: [FFmpeg](https://ffmpeg.org/) for video export

### Install and run

```bash
git clone --branch v0.1.0 https://github.com/beautifulrem/forge-neo-remi.git forge-neo-remi
cd forge-neo-remi
```

Use the tag of the [latest release](https://github.com/beautifulrem/forge-neo-remi/releases/latest) (`v0.1.0` above is an example); for the Nightly prerelease or the development branch (`remi`), see [Updating and Rolling Back](#updating-and-rolling-back).

- **Windows:** Run `webui-user.bat` (set `COMMANDLINE_ARGS` there, or in a git-ignored `webui.settings.bat`, which `webui.bat` loads after `webui-user.bat`, so a `COMMANDLINE_ARGS` set there replaces the one in `webui-user.bat`). For `uv`, run `uv venv venv --python 3.13 --seed` first and add `--uv` to `COMMANDLINE_ARGS`.
- **Linux / macOS:** Run `./webui.sh` (prefers `python3.13` or uses `uv`; macOS installs native PyPI `torch`/`torchvision`). Customize via git-ignored `webui.settings.sh`:

```bash
export PYTHON="/path/to/python3.13"
export COMMANDLINE_ARGS="--uv"
# export TORCH_COMMAND="pip install torch torchvision"
```

First launch installs dependencies, builds `webui/dist`, and prints `Running on local URL:  http://127.0.0.1:7860/` (pass `--autolaunch` to open automatically). Place models under `models/` (`Stable-diffusion`, `VAE`, `text_encoder`, `Lora`, …) and refresh in **Networks** (`Alt+N`). See the upstream [Unix guide](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Unix) for OS packages.

### The web interface build

`launch.py` automatically runs `pnpm install --frozen-lockfile && pnpm build` (via `pnpm`, Corepack, or `npx pnpm@12`) whenever `webui/dist` is missing or stale. Without Node.js, an existing build is reused with a staleness warning, or the server runs API-only with build instructions in the browser. To prebuild on another machine and copy `webui/dist` over:

```bash
cd webui && pnpm install --frozen-lockfile && pnpm build
```

Disable auto-build with `REMI_SKIP_WEBUI_BUILD=1` (`0`/`false`/`no`/`off`/empty keep it enabled), `--skip-install`, or `--skip-prepare-environment`.

### Docker (NVIDIA or AMD GPU)

Build from the repository root (compiles `webui/dist` in a Node stage; runtime image uses Python 3.13, launcher PyTorch pins, and no Gradio). Persistent data lives in `/home/remi/data`, passed via `REMI_DATA_DIR` to `--data-dir` (`launch.py` itself ignores `REMI_DATA_DIR`). See [docker/README.md](../../docker/README.md).

```bash
# NVIDIA
docker build --build-arg REMI_REVISION="$(git rev-parse HEAD)" -f docker/Dockerfile -t remi-webui .
docker run --gpus all -p 127.0.0.1:7860:7860 -v remi-data:/home/remi/data remi-webui
# AMD (ROCm)
docker build --build-arg REMI_REVISION="$(git rev-parse HEAD)" -f docker/Dockerfile.rocm -t remi-webui-rocm .
docker run --device /dev/kfd --device /dev/dri --group-add video -p 127.0.0.1:7860:7860 -v remi-data:/home/remi/data remi-webui-rocm
```

Containers listen on `0.0.0.0` without a login, so commands publish to `127.0.0.1` only. For remote access, configure `--auth-file` ([docker/README.md](../../docker/README.md#run)) and read [Security and Remote Access](#security-and-remote-access). Because `--listen` is active, UI extension installs are disabled: place extensions in the volume's `extensions/` directory and restart, or add `--enable-insecure-extension-access` with authentication.

### Recommended first Anima run

Select an Anima checkpoint, text encoder, and VAE in the model bar, open **Anima Remi Presets**, and apply **Official Base/Aesthetic — Safe (Recommended)** (`ER SDE`, 36 steps, CFG 4.5) — or **Official Turbo** (`Euler`, 10 steps, CFG 1) / **Turbo + NAG** for Turbo checkpoints. Generate a clean baseline first, then enable one advanced feature at a time using the same seed.

## Launch Options

Pass flags in `COMMANDLINE_ARGS` or directly to `python launch.py`. Run `python launch.py --help` for the full list including extension flags (`--agent-scheduler-sqlite-file`, `--controlnet-loglevel`, `--lora-dir`).

**Server and access**

| Option | Purpose |
| --- | --- |
| `--port N` | Listen port (default: first free from 7860; 7861 with `--nowebui`) |
| `--listen` / `--server-name HOST` | Bind `0.0.0.0` or a specific interface/host |
| `--subpath /sd` | Serve under a reverse-proxy path prefix (stripped or preserved) |
| `--forwarded-allow-ips 127.0.0.1` | Comma-separated proxy IPs/CIDRs trusted for `X-Forwarded-For` / `X-Forwarded-Proto` and, in the same-origin check, `X-Forwarded-Host` / `Forwarded: host=` / `X-Forwarded-Port` |
| `--tls-keyfile KEY --tls-certfile CERT` | Serve HTTPS (marks session cookies `Secure`) |
| `--auth user:pass[,…]` / `--auth-file PATH` | Require login for UI, `/api/v2`, files, and WebSocket (replaces `--gradio-auth*`) |
| `--source-url URL` | AGPL-3.0 §13 source URL shown on sign-in & Settings (env fallback: `REMI_SOURCE_URL`; set for modified deployments; [licensing.md](licensing.md)) |
| `--api` / `--api-auth user:pass[,…]` | Enable A1111 `/sdapi/v1` and optional HTTP Basic credentials |
| `--api-no-auth-on-localhost` | Exempt direct localhost `/sdapi/v1` & extension API calls when `--auth` is set without `--api-auth` |
| `--nowebui` | API-only mode (`/api/v2`, `/sdapi/v1`), default port 7861 |
| `--cors-allow-origins URLS`, `--cors-allow-origins-regex RE` | Allow cross-origin browser frontends or extra loopback hostnames |
| `--enable-insecure-extension-access` | Allow UI extension installs/updates while listening on the network |
| `--hide-ui-dir-config` | Hide server path inputs/settings, "show in folder", `params.txt` paste fallback, and queue import paths |
| `--freeze-settings`, `--freeze-settings-in-sections`, `--freeze-specific-settings` | Make settings read-only |
| `--autolaunch` / `--ngrok TOKEN` / `--timeout-keep-alive N` / `--api-server-stop` | Auto-open browser / ngrok tunnel / keep-alive seconds / enable `/sdapi/v1/server-kill\|restart\|stop` |

**Paths, installation, models and workers**

| Option | Purpose |
| --- | --- |
| `--data-dir PATH` | Base directory for settings, styles, outputs, extensions, `models/`, and `remi-data/` |
| `--model-ref PATH` / `--ckpt-dirs PATH` | Central `models/` path / repeatable extra checkpoint directories |
| `--forge-ref-a1111-home` / `--forge-ref-comfy-home` / `--forge-ref-comfy-yaml` | Reuse A1111/ComfyUI model directories or `extra_model_paths.yaml` |
| `--uv`, `--uv-symlink`, `--uv-local-cache` | Install Python packages with `uv` |
| `--skip-install`, `--skip-prepare-environment` | Skip dependency install and frontend build |
| `--sage` / `--flash` | Install optional attention backends (native PyTorch attention is often most compatible) |
| `--sparge` | Install SpargeAttn (`spas_sage_attn`), the kernel of the RadialAttention extension: the prebuilt wheel on Windows, a source build on Linux (needs the CUDA toolkit, `nvcc`); `SPARGE_PACKAGE` names another wheel |
| `--nunchaku` | Install [Nunchaku](https://huggingface.co/tonera/vitoom-nunchaku) for SVDQuant checkpoints. Its wheels are built for the CUDA 13.0 PyTorch only (NVIDIA driver 580+, CPython 3.11–3.13, Linux x86_64 and Windows); no build exists for the cu126 PyTorch the launcher installs below driver 580, so there it skips the install and says what to change: update the driver, then relaunch with `--reinstall-torch --nunchaku`. `NUNCHAKU_PACKAGE` overrides the wheel |
| `--disable-extra-extensions` / `--disable-all-extensions` | Disable user extensions or all extensions |
| `--disable-preset sd xl …` / `--sort-preset` | Hide specific UI presets / sort presets alphabetically |
| `--force-w4a8` / `--use-ck-attention` / `--enable-triton-backend` / `--pynvml` | Load `convrot_w4a4` as `w4a8` / Comfy-Kitchen attention / Triton kernels / NVML free VRAM |
| `--worker-process` | Run queued generations in an isolated Forge worker subprocess (`SubprocessWorker`): the child boots lazily on the first job, so a crash during generation cannot take the server down. Skip advances to the next batch item. With `interrupt_after_current` enabled, the first interrupt lets the current item finish and the second stops immediately. Both controls also work with `--worker-gpus` |
| `--worker-gpus 0,1` | Run queued generations on one Forge worker subprocess per listed GPU index (`WorkerPool`); empty entries (`0,,1`, `,0`) and invalid identifiers refuse startup, duplicate numeric ids dedupe (`0,00` is one worker), and an unavailable device fails that worker's boot — a launch check, not a guarantee the hardware is exercised |
| `--worker-mlx` | Enable the optional Apple Silicon MLX / `mflux` sidecar worker (needs the `mflux-generate` command on PATH — the Python package alone is not enough, and `GET /api/v2/workers` says so honestly); jobs opt in with `"mlx_model": "schnell"` or `"dev"` on `POST /api/v2/jobs` (basic txt2img fields only, never an automatic route), 409 when the sidecar is unavailable, and a queued `mlx_model` job fails rather than falling back to Forge when it is gone |

Env equivalents when flags are omitted: `REMI_WORKER_PROCESS=1`, `REMI_WORKER_GPUS=0,1`, `REMI_WORKER_MLX=1`. On Apple Silicon, `REMI_MPS_DEQUANT_CACHE_MB` sets the MPS dequantized-weight cache size in MiB (`0` disables; default: 25% of the free unified memory left after subtracting the inference reserve and a 512 MiB margin, capped at 2 GiB).

**Low VRAM and repeatable images.** `--lowvram` keeps as much of the diffusion model in VRAM as fits and streams the rest from system memory at every step; `--reserve-vram GB` leaves that much VRAM unused. How much fits does not change the image: a streamed layer computes exactly what it computes in VRAM, a LoRA included. `--lowvram` does move the text encoders (CLIP, T5) to the CPU, which changes the conditioning slightly, so its images differ a little from a run without it; `--text-enc-device cuda:0` keeps them on the GPU, and then a model that only partly fits gives the same image as a full load.

**Changed options.** Removed Gradio flags cause startup refusal: replace `--gradio-auth` / `--gradio-auth-path` with `--auth` / `--auth-file`, and drop `--gradio-debug`, `--gradio-allowed-path`, and `--no-gradio-queue`. `--share` logs a warning only (use `--listen`, a reverse proxy, or `--ngrok`). `--use-textbox-seed`, `--ui-config-file` (`ui-config.json` is ignored), `--api-log`, `--ngrok-region`, and `--add-stop-route` have no effect. `--theme light|dark|system` sets the initial browser theme (`?__theme=light` overrides). `--agent-scheduler-sqlite-file` points the Queue importer to an old Agent Scheduler database. See upstream [extra installations](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations) before adding attention packages.

## Where Data Is Stored

All paths are relative to `--data-dir` (default: installation directory):

| What | Location |
| --- | --- |
| Settings & styles | `config.json` (`--ui-settings-file`), `styles.csv`, `user.css`, `notification.mp3` (falls back to install dir) |
| Outputs & models | `output/{txt2img,img2img,extras}-images`, `models/` (or `--model-ref`) |
| Extensions & backups | `extensions/`, `config_states/` (old install-dir backups remain restorable), `extension-data/` (built-in presets/templates) |
| **Remi data** (`remi-data/`) | `jobs.db` (queue, history, pipelines), `files.db` (index, stars, boards, lineage), `recipes.db`, `prompt-tools.db`, `uploads/` & `outputs/` (pruned after `remi_upload_retention_days` unless queued/starred/on a board), `thumbs/`, `networks/`, `secret.key` and `revoked-sessions.json` (only with `--auth` / `--auth-file`) |
| Browser local storage | Draft form values, theme, language, pane sizes (reset via Generate → "Reset all parameters") |

Preserve `remi-data/` across migrations or Docker volumes; deleting it clears queue/history/stars/boards/prompt history without touching `output/`.

## Updating and Rolling Back

Remi is published on three channels. Pick one by the branch or tag you check out; the running version is printed at startup and shown on **Settings → Server and models** (for example `0.1.0 (alpha), stable 1a2b3c4d5`).

| Channel | Check out | What it is |
| --- | --- | --- |
| **Stable** (recommended) | a release tag `vX.Y.Z` | The latest formal release ([Releases](https://github.com/beautifulrem/forge-neo-remi/releases/latest), [CHANGELOG](../../CHANGELOG.md)). Releases pass every check, including Windows, before they are published. While the stage reads *alpha*, expect changes between versions. |
| **Nightly** | a prerelease tag `vX.Y.Z-nightly.N` | A prerelease of the `remi` tip, published after its push checks pass; only the current one is kept and it is never GitHub's latest release. For trying fixes before a release. |
| **Development** | the `remi` branch | Every commit as it lands. |

```bash
# follow releases (from a remi checkout too)
git fetch origin --tags
git switch --detach v0.1.0                   # the tag of the release you want — see Releases
# later updates: fetch again and switch to the newer tag

# To try a Nightly, replace NIGHTLY_TAG with the current tag from Releases:
# git switch --detach NIGHTLY_TAG
git switch --detach v0.1.0

# follow development
git switch remi && git pull
```

**Data snapshots.** `remi-data/remi-version.json` records which Remi last opened the data. When another version starts on it (an update, a channel switch, a rollback), Remi first copies `jobs.db`, `files.db`, `recipes.db`, `prompt-tools.db` and `config.json` into `remi-data/backups/<time>-<from>-to-<to>/` (the newest three are kept), then migrates the data if the new version needs to. Outputs, models and extensions are not copied. A Remi older than the data's layout stops with a message instead of writing into it (`REMI_ALLOW_NEWER_DATA=1` starts it anyway). Backup listings and rotation skip unreadable or malformed manifests and leave those folders on disk.

**Rolling back from v0.1.0 to v0.0.1.** Stop Remi. With v0.1.0 still checked out, list the snapshots and restore the one from before the upgrade. Replace `NAME` with the snapshot name for the `0.0.1` to `0.1.0` update. Switch to the old version only after the restore succeeds, then start Remi again.

```bash
# On Windows, use venv\Scripts\python.exe in place of venv/bin/python.
venv/bin/python -m remi.data_version list
venv/bin/python -m remi.data_version restore NAME
git switch --detach v0.0.1
```

If you use `--data-dir` or `--ui-settings-file`, pass the same options before `list` and `restore`. The restore command first backs up your current data. It then returns jobs, the gallery index, recipes, prompts and settings to their pre-upgrade state. Output files stay on disk. To keep records created since upgrading, copy the safety snapshot elsewhere before it rotates out.

**Docker**: the image is built from your checkout, so switch channel or version as above, then rebuild ([docker/README.md](../../docker/README.md)).

## Keyboard Shortcuts

Press `Ctrl/⌘+K` for the command palette or `?` outside text inputs for the app (or image editor) shortcut sheet.

| Scope | Shortcuts |
| --- | --- |
| Global | `Ctrl/⌘+K` command palette · `?` shortcuts · `Alt+N` Networks drawer |
| Generate | `Ctrl/⌘+Enter` generate (or interrupt & restart) · `Ctrl/⌘+Shift+Enter` enqueue · `Alt+Enter` skip · `Esc` interrupt · `←`/`→` select result, `Enter` open, `Delete` remove |
| Prompt editor | `Ctrl/⌘+↑`/`↓` adjust weight · `Alt+←`/`→` move tag · `Tab`/`Enter` accept completion · `Ctrl/⌘+Z` undo · `Ctrl+Y`/`⌘⇧Z` redo |
| Image editor | `B` brush · `E` eraser · `G` fill · `M` rect · `L` lasso · `I` eyedropper · `H` hand · `[`/`]` size · `W`/`A`/`S`+wheel size/opacity/softness · hold `Shift` erase · `Ctrl/⌘+I` invert mask · `R`/`0` fit · `1` 100% · `+`/`−` zoom · `F` maximize · `Space`/right-drag pan · staged: `←`/`→`, `Enter`, `Esc` |
| Lightbox / Gallery | Lightbox: `←`/`→`, `Home`/`End`, `+`/`−`/`0`/`1`, `S` download, `T` tile, `B` RGBA backdrop, `Esc` · Gallery: arrows, `Enter`, `Space` select, `F` star, `Ctrl/⌘+A`, `Delete` |
| Networks / Queue / Extras / Settings | Networks: `/` search, `Enter` apply, `I` info, `E` edit · Queue: `Space` grab/drop, `↑`/`↓` reorder · Extras: `Ctrl/⌘+Enter` / `Ctrl/⌘+Shift+Enter` / `Esc` · Settings: `/` search, `Ctrl/⌘+S` apply |

## Migrating from the Gradio UI

Models, `config.json`, `styles.csv`, `output/`, and infotext carry over unchanged (`ui-config.json` is not read).

| Legacy Gradio UI | Remi WebUI |
| --- | --- |
| txt2img / img2img tabs & sub-tabs | **Generate** page (`txt2img`/`img2img` toggle) + **Source** mode picker & stage **image editor** |
| Top model dropdowns & Quicksettings | Header **model bar** & pinned ⚡ quick settings |
| Extra Networks / PNG Info / Settings / Extensions / Merger | **Networks** drawer (`Alt+N`) & dedicated **PNG Info**, **Settings**, **Extensions**, **Checkpoint Merger** pages |
| Agent Scheduler / Prompt Queue / Repeat Generate | **Queue** page + Generate menu; settings notes in [agent-scheduler README](../../extensions-builtin/agent-scheduler/README.md) |
| Prompt All-in-One / TagComplete / Bracket checker | Built-in prompt tools bar (auto-imports history/favorites; [README](../../extensions-builtin/sd-webui-prompt-all-in-one-neo/README.md)) & built-in tag completion ([README](../../extensions-builtin/sd-webui-tagcomplete-neo/README.md)) |
| `/file=` & legacy extension REST APIs | `/api/v2/files/{id}`, `/api/v2/jobs`, `/api/v2/queue/*`, `/api/v2/prompt-tools` (legacy routes return `410 Gone`) |

- **Queue import:** Open **Queue → ⋯ → Import from Agent Scheduler or Prompt Queue…** (read-only, idempotent; reads `extension-data/agent-scheduler/task_scheduler.sqlite3` or `--agent-scheduler-sqlite-file` and `extension-data/sd-webui-prompt-queue/queue.json`). If a Prompt Queue file has an `items` field, it must be a JSON array.
- **Third-party extensions:** Processing-only scripts and `/sdapi/v1` clients keep working (`--api`). Gradio `ui()` scripts or Gradio imports are disabled and reported in console & `GET /api/v2/app` (`not_ported`); see [extension-guide.md](extension-guide.md).

## Built-in Extensions

All bundled extensions are ported to `remi.ui` and tested with Remi: Agent Scheduler (the **Queue** page), ADetailer Neo, NegPiP, Detail Daemon, Prompt Anchor, Prompt Blacklist, Post Processing Suite, Lock img2img Steps, JoyCaption, Prompt Workshop, JSON Builder, Prompt Tools, TagComplete, localization packs (Language Diffusion), Extra Options section, built-in LoRA networks and LoRA Control (per-step LoRA schedule), Forge ControlNet (preprocessors, ControlLLLite, IP-Adapter), MultiDiffusion, Image Stitch, Soft Inpainting, Never OOM, Sparse/Radial attention, compile, PiD, and the full Anima suite (Guidance, Regional, FreeFuse, Artist Mixer, DAVE, Cross-Attention Boost, LoRA layer/stage tools, Prompt Rescale, Resolutions, Dynamic Shift, Hires Guard, Spectrum, Presets).

**RadialAttention** (Wan 2.1 / 2.2 video) runs on SpargeAttn (launch once with `--sparge`) or, without it, on a built-in Triton kernel: an RTX 30 series card or later and the `triton` package, which PyTorch's Linux CUDA wheels bring along (49 frames at 480p on an L4: 86 s against 90 s dense). With neither the panel stays hidden; the console says at startup which one it is. On Linux there is no published wheel, so the launcher builds a pinned commit of [woct0rdho/SpargeAttn](https://github.com/woct0rdho/SpargeAttn) against the installed PyTorch; that needs the CUDA toolkit of the same major version as PyTorch's CUDA, and takes about 20 minutes (21 on a Colab L4). A run with the panel on writes `RadialAttention: …` into the infotext and logs the mask it uses (latent frames, tokens, the share of attention kept). The speed-up grows with the frame count and the frame size, because few frames keep most of the attention. Radial starts to pay once the mask skips about 10,000 tokens a query (the video's tokens times the share it drops). On Wan 2.1 1.3B on an A100 with the panel defaults, a whole job measured:
- 768x512 (832x480 has 2% more tokens): 0.95x at 17 frames, 1.06x at 33, 1.10x at 49, 1.17x at 65, 1.22x at 81.
- 1280x720: 1.03x at 17 frames, 1.18x at 33, 1.31x at 49.

So use it from about 49 frames at 480p and 33 at 720p. Below that it still runs, as in the reference implementation, but the job warns `RadialAttention is no faster than dense …` and the infotext gets `RadialAttention warning: too short to speed up (…)`.

**Video frames** follow the UI preset: the Frames field (`batch_size`) of a video preset (`wan`) goes up to 241, an image preset's Batch Size stops at 8. A job asking more than its preset allows is refused with an error that names the preset (it used to run with 8, which Wan cut to 5); select the video preset first, also over the API (`PATCH /api/v2/options {"forge_preset": "wan"}`). Wan makes 4n + 1 frames: another count runs with the nearest one below, and the job says so in a warning.

- **ControlNet models and errors:** A file added to `models/ControlNet` while the server runs is listed after any model refresh (the unit panel's refresh, **Networks → refresh all** or `POST /api/v2/models/refresh`); a unit naming a model the list lacks rescans the folder first. A unit that cannot run (its model is missing, is no control model, or is made for another family, or it names a preprocessor this build lacks, such as A1111's `normal_bae`, which upstream Forge removed: use `normal_midas` or a ready normal map with `None`) is skipped, the other units still run, and the job carries a warning naming the unit and the reason; so does a unit that fails while sampling or in its after-sampling step (also in `/sdapi/v1` `info.comments`).
- **What to expect from some units** (each checked against ComfyUI or VideoX-Fun on the same weights, seed and settings): **reference_only** on SDXL carries the reference's subject, pose and setting but only part of its colours (ComfyUI-Advanced-ControlNet's `reference_attn` is no stronger); for colours and identity use IP-Adapter, and keep **Style Fidelity** below 1, where both overcook the picture at normal CFG. A Fun ControlNet-Union **inpaint** fills the mask from what is around it: a mask that leaves part of the subject outside regrows that subject (ComfyUI and VideoX-Fun do the same), so mask the whole subject to replace it. On Z-Image 2.1 a **pose** wants a full `dw_openpose` map (hands and face included) at a weight of about 0.9 to 0.95 (VideoX-Fun's examples use 0.90): at 0.75 the model often keeps its own pose, and at 1.0 it paints the map's colours into the picture on some seeds (VideoX-Fun's own pipeline does too, on about one seed in eight with its own noise). A body-only skeleton seldom holds at any weight and can paint them in from 0.9. Two or more Z-Image 2.1 units on one picture are combined as in ComfyUI: each acts on the image only, while a single unit also acts through the prompt, as in VideoX-Fun (which has no second unit). Adding a second unit therefore changes what the first one gives; at 0.75 each the result matches ComfyUI's. A canny unit on Qwen-Image 2.1 **img2img** below denoise 1 keeps the init image's outlines next to the map's (at 0.8 most of them, as in ComfyUI); use denoise 1 for the map alone. A unit set to **High res only** acts only in the Hires pass, which keeps the first pass's layout, so its effect grows with the Hires denoise. Inpaint itself, with or without a unit, noises the area outside the mask with fresh seeded noise at every step, as Forge always has, while ComfyUI's SetLatentNoiseMask reuses the job's starting noise there: Remi repeats its own image for a seed, but inside the mask it differs from ComfyUI's for the same seed (on Z-Image 2.1, 8 to 27 mean pixel difference, which falls to 1 to 2 when the starting noise is reused).

## Security and Remote Access

By default the server binds `127.0.0.1` only. See [security.md](security.md) for the full threat model and checklist.

- **Auth & exposure:** `--auth` / `--auth-file` protect UI, `/api/v2`, files, WebSocket, `/internal`, `/docs`, and extension routes (30-day sessions, 10-failure/min lockout, HTTP Basic for scripts). Use `--listen` only with `--auth` and TLS (reverse proxy or `--tls-keyfile`/`--tls-certfile`). `/sdapi/v1` uses `--api-auth` or `--auth` unless `--api-no-auth-on-localhost` is set.
- **Origin & host guards:** Cross-site write/WebSocket requests and DNS rebinding are rejected. Allow external browser origins explicitly via `--cors-allow-origins` (`*` never grants credentials or write access). `--enable-insecure-extension-access` is required to manage extensions while listening on the network.
- **Files & outbound traffic:** Files use opaque IDs; uploads enforce type/size (`remi_upload_max_mb`); HTML/infotext are sanitized. Outbound traffic occurs only for explicitly invoked features (extension index, configured translation/LLM provider, first-use model downloads for CLIP Modulation, JoyCaption, ControlNet preprocessors, ADetailer, ESRGAN-family upscalers, CodeFormer/GFPGAN face restorers, and IP-Adapter's InsightFace models, plus Anima CNS's gamma table from GitHub).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| **"The web interface is not built"** / build fails | Install Node.js 22.18+ or 24.11+ and restart, or run `pnpm install --frozen-lockfile && pnpm build` in `webui/` (set `HTTPS_PROXY` behind a proxy) and copy `webui/dist` ([The web interface build](#the-web-interface-build)). |
| **Stale page after update** | Reload the browser; if unchanged, check why `webui/dist` was not rebuilt. |
| **403 "Unknown host refused"** | Accessing loopback via another hostname: pass `--listen`/`--server-name`, allow via `--cors-allow-origins=https://your.host`, or forward `Host: localhost`. |
| **403 "Cross-site request refused"** | Allow browser origin via `--cors-allow-origins`; behind a reverse proxy, forward the public host in `Host`, `X-Forwarded-Host`, or `Forwarded: host=` (plus non-default port or `X-Forwarded-Port`); `X-Forwarded-Host`, `Forwarded: host=`, and `X-Forwarded-Port` are honored only from proxies listed in `--forwarded-allow-ips` (see [Reverse proxies](api.md#reverse-proxies)). |
| **Red connection dot / blank page under subpath** | Forward WebSocket upgrades for `/api/v2/ws` (`Upgrade` / `Connection: upgrade`), enable live previews in Settings, and pass `--subpath /your/prefix`. |
| **Port busy / Login doesn't stick** | Without `--port`, Remi tries 7860–7879 (7861–7880 with `--nowebui`; check `Running on local URL:`). With TLS/HTTPS, session cookies are `Secure` and scoped to `--subpath` — open the HTTPS URL. |
| **Missing extension / "extension access is disabled"** | Check console or `GET /api/v2/app` (`not_ported`) for unported Gradio extensions. Pass `--enable-insecure-extension-access` only on trusted networks. |
| **Odd form values / OOM / Slow runs** | Use Generate → "Reset all parameters" for browser drafts. For VRAM/speed, use Never OOM, Diffusion in Low Bits, smaller batches, and native PyTorch attention. |

## Compatibility Notes

- Training features and legacy models/components removed by Forge Neo are not restored.
- CUDA-only backends (e.g. FlashAttention) are unavailable on Apple Silicon / non-CUDA platforms.
- **Sparse Attention** defaults to Tau 1.3, Timestep Range 0.3-1.0 and 256 extra tokens: sparse attention on the first steps (the old 0.15 start) duplicated subjects. It pays off with many tokens (pixels / 256 on most models): about 1.1x at 1536² and 1.15-1.25x at 2048² on an A100 (Anima, Z-Image); below the Tokens Threshold (4,096) attention stays dense.
- `torch.compile` (whole-model and **Anima per-block**) automatically falls back to eager on steps where NAG, NegPiP, Regional, FreeFuse, Artist Mixer, DAVE, Cross-Attention Boost, or Sparse Attention are active so cached graphs never silently skip them.
- **Anima FlowMatch** falls back to Simple on non-flow models. On flow models (Anima, Flux), SD-scale schedulers (Karras, Exponential, Polyexponential, KL Optimal, Align Your Steps) warn; DDIM, PLMS, and Kohaku LoNyu Yog are refused. CFG++ samplers preserve the negative prompt at CFG 1.
- Real checkpoint outputs remain the final test; unit tests do not certify visual quality for every checkpoint or quantization.
