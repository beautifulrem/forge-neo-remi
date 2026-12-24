# Changelog

Remi's releases, newest first. Formal releases are tagged `vX.Y.Z` and published on the [Releases page](https://github.com/beautifulrem/forge-neo-remi/releases); while the stage in brackets reads *alpha*, expect changes between versions. The `remi` tip is also published as a single **Nightly** prerelease (`vX.Y.Z-nightly.N`) once its push checks pass, never marked as the latest release. Updating, switching channel and rolling back: [usage guide](docs/remi-webui/usage.md#updating-and-rolling-back). How releases are made: [releasing.md](docs/remi-webui/releasing.md).

Add user-visible changes under **Unreleased** as they land (Added, Changed, Fixed, Removed; **Upgrade notes** for anything a user must do: a changed launch option, a data migration, a model to download again).

## Unreleased

### Added

- **Spark-Attn** in Sparse Attention: a fixed share of key blocks stays exact. It needs the fused kernels (NVIDIA RTX 30 series and later, or AMD with matrix cores). Sparse Attention now also runs on models with 64, 96 or 256 channels per head.
- Live previews can follow a percentage of the steps instead of a step count.
- `--fast-fp16-excl-bf16`: `--fast-fp16` without converting bf16 models. `[model_architecture]` in file name patterns. 3-bit and 5-bit INT8-family checkpoints (`w3a8_int8`, `w5a8_int8`).

### Changed

- **Synced with Forge Neo `8b582a82`** (comfy-kitchen 0.2.43). Text encoders stored in bf16 now run in bf16 where the device supports it, so images from the same seed can differ slightly; `--fp16-text-enc` brings the old behavior back. TAESD previews are decoded in tiles when VRAM is short, model lists sort by folder and then name, and a refresh no longer races with checkpoint hashing.
- **Adaptive Unconditional CFG Caching (FasterCache) & 6-Model Full-Precision CUDA Benchmark Suite (`backend/sampling/adaptive_cfg.py`, `tools/perf/bench_accel_suite.py`):** Added universal zero-weight-quantization unconditional CFG branch caching with FasterCache 2D Fourier frequency-weighted residual compensation, dynamic drift gating, and automatic regional/ControlNet/CFG=1 bypass (`REMI_ADAPTIVE_CFG_CACHE`), plus an end-to-end 6-model benchmark harness covering Anima, FLUX, Qwen-Image, MOSS-Image, Z-Image, and SDXL.
- **NVIDIA CUDA Asynchronous Double-Buffered Block-Level Prefetcher (`backend/patcher/block_prefetch.py`):** Packs offloaded sequential blocks across Anima, FLUX.1/2/3, Qwen-Image v1/2.1, MOSS-Image, Z-Image, and SDXL into 256-byte-aligned pinned CPU flat slabs and streams them via two reusable GPU slabs on a dedicated `torch.cuda.Stream`, delivering 40–85% block VRAM savings with 0.000000 MAE (zero weight quantization) and automatic integration in `ModelPatcher.load` (`REMI_BLOCK_PREFETCH=0` kill switch).
- **NVIDIA CUDA Attention Suite (Sage / Comfy-Kitchen INT8, Tensor-Core Sparse, 2D Spatial Radial):** Upgraded `attention_comfy_kitchen_int8` (always-defined CUDA eligibility pre-check, runtime fallback, and `REMI_INT8_ATTN_DENSE_BLOCKS` sensitive-block dense fallback) and `attention_sage` (`sm_scale`, `enable_gqa`, BF16 cast on Ampere+, mask/Sage3 pre-checks); eliminated `sd_forge_sparse`'s per-call `float(sigmas[0])` CUDA sync stall and added shared NVIDIA CUDA block-sparse attention (`backend/nn/_triton_sparse_attn.py`: Triton FlashAttention-2 on SM 8.0+ and Super-Tile Tensor Core SDPA on SM 7.5+) unlocking `head_dim=64` (SDXL) and SM 7.5 GPUs; extended `sd_forge_radial` with 2D Spatial Tiled Log-Radial Attention and zero-dependency CUDA fallback across Anima, FLUX, Qwen-Image, MOSS-Image, Z-Image, and SDXL.
- **Cross-step TeaCache, FirstBlock, DeepCache, and CPU-pinned Spectrum history:** Spectrum now includes `TeaCache` (0-block skip via self-calibrated modulation drift) and `FirstBlock` (Block-0 residual drift skipping Blocks 1..N-1) across Anima, FLUX.1/2, Qwen-Image v1/2.1, MOSS-Image, and Z-Image, `DeepCache` shallow-branch trunk reuse for SDXL/UNet, and automatic CUDA CPU-pinned feature history offload (`REMI_SPECTRUM_CPU_HISTORY`, cutting Spectrum VRAM overhead by up to 90%).
- **Multi-model full-precision acceleration seams and lossless caching:** FLUX.1 / FLUX.2, Qwen-Image, FLUX.3, MOSS-Image, Z-Image, and SDXL gain lossless cross-step RoPE, text-projection, and SDXL cross-attention K/V caching, proper `transformer_options` / `block_index` propagation for Sparse and Radial Attention overrides, pre-head Spectrum/TeaCache forecasting seams on FLUX and Qwen-Image, and NVIDIA CUDA fused AdaLN / RMS-gated residual / Triton `situ` paths without weight quantization.
- **Inference performance (Apple Silicon MPS & NVIDIA CUDA).** Reduced steady-state end-to-end generation latency by over 10% on both MPS and CUDA (MPS output is pixel-identical; CUDA BF16 output differs by rounding only, PSNR above 66 dB): added a fast lossless Sub-filter + Huffman PNG encoder with `export_for_4chan` size bounds (PNG files of flat images such as screenshots get larger, about 1.3-2x; `REMI_FAST_PNG=0` keeps the smaller files), eliminated the VAE decode GPU→CPU→GPU→CPU round-trip and single-chunk staging copy, added a resident unpatched fast path in `ForgeOperations`, added direct eager CUDA `comfy-kitchen` dispatch and a bounded zero-sync cross-attention K/V cache for Anima, added bitwise-exact MPS Metal kernels (Anima RMSNorm+RoPE, in-place attention scale+softmax, resident BF16 column-major Linear layout, and WanVAE `RMS_norm`), and added a CUDA Triton `Decoder3d` `channels_last_3d` + fused `RMS_norm+SiLU` path for WanVAE. Each fast path can be disabled individually via `REMI_*=0` environment variables.

## 0.1.0 (alpha) - 2026-12-13

### Highlights

- **Pick up a pipeline where you left off.** To redo the final upscale, choose **Re-run from stage** on that step and confirm the run. Remi reuses eligible earlier results. **New run** keeps the same stages and starts a separate history entry.
- **Keep your place in the gallery.** New images appear at the top of the newest-first view while the image you are looking at stays in place. Reconnecting refreshes the first page without reloading every page you have browsed.
- **Edit with more control.** Combine up to three references in Qwen-Image-Edit, extend an image with FLUX.1 Fill, or guide MOSS-Image with a reference, a color map or a depth map.
- **Keep working after a failed job.** With `--worker-process`, a crash in the generation process leaves the server running. If only some outputs could be saved, the job keeps those files and shows a warning.

### Upgrade notes

- **The first launch upgrades your databases to generation 2.** Remi saves the existing databases and `config.json` under `remi-data/backups/` first. It keeps the three newest snapshots. Images, videos, models and extensions are outside the snapshot. Back them up separately if needed.
- **Expect a one-time cache miss.** Existing pipeline history stays available. The first rerun recomputes old stages because the new cache checks the model, settings, references and output files before reusing a result.
- **Returning to v0.0.1 requires a restore.** Stop Remi and restore the pre-upgrade snapshot using v0.1.0 before switching back. This returns the queue, history and settings to their earlier state. Remi saves the state it replaces in a separate snapshot. [Rollback instructions](https://github.com/beautifulrem/forge-neo-remi/blob/v0.1.0/docs/remi-webui/usage.md#updating-and-rolling-back).
- **The `stable` branch has retired.** Follow release tags such as `v0.1.0` for updates. Each new Nightly replaces the previous Nightly on GitHub.

### Added

#### Image generation and editing

- **Stable Diffusion 3.5 and SD3** support includes Large, four-step Large Turbo, Medium with Skip Layer Guidance, and SD3 Medium. Load single files, Diffusers folders, FP8 or GGUF with bundled or separate text encoders. The weights use the Stability AI Community License.
- **Qwen-Image-Edit 2509 and 2511** accept single files, Diffusers folders, Lightning LoRAs and lightx2v scaled FP8 merges. Remi detects the 2511 reference timestep automatically. You can override it in Settings.
- **FLUX.1 Fill, Depth and Canny [dev]** support inpainting, outpainting and image guidance. Use **Resize and Fill** to extend the canvas. For Depth or Canny, supply a ControlNet image with **Model** set to **None**. Both standalone models and the corresponding LoRAs on FLUX.1 [dev] are supported. The weights use the FLUX.1 [dev] non-commercial license.
- **MOSS-Image** lets you choose vision, reference latents or both. Adjust reference strength and vision size, pass vision to the negative prompt, or turn off reference KV caching to save memory. Color and Depth controls run as ControlNet units.
- **Anima** supports the Scribble+Canny reference control-LoRA as a ControlNet unit.
- **Wan** can use Radial Attention with `--sparge`. Installing the kernel requires a source build. The job tells you when a clip is too short to benefit.

#### Queue and automation

- **Apple Silicon** users can enable `--worker-mlx` and select FLUX.1 `schnell` or `dev` per job with `mlx_model` on `POST /api/v2/jobs`. This requires `mflux-generate` on PATH and supports basic text-to-image parameters.
- **Experimental multi-GPU support** starts a separate worker per listed device with `--worker-gpus 0,1`. Concurrent generation on two physical NVIDIA GPUs in one machine still needs hardware verification. The option cannot be combined with `--cpu`.
- **API clients** can preview a restart with `from_stage` on `POST /api/v2/chains/preview`. Use `GET /api/v2/queue/storage` or the `queue.storage_pending` event to see jobs waiting for a database write. A `job.failed` event can include successfully saved outputs.
- **Extension authors** can use `remi.ui.task_button` and `remi.ui.send_button`. Extensions that depend on these helpers can set `min_remi_version` to `0.1.0`. The extension API stays at 1.0.

### Changed

- **Pipeline previews** show **Estimate** until the server confirms the plan. **Run pipeline** reruns the open run. Generation stages dispatched to a Forge worker pool bypass the stage cache.
- **Repeatable results** for SVDQuant (Nunchaku) has **Auto**, **On** and **Off** modes. Auto enables repeatable generation for Qwen-Image and Z-Image, and for FLUX.1 with both CPU Offload and Use Pinned Memory. Generation info identifies the engine used.
- **Image-to-image, inpainting and FLUX.1 Fill** now encode input images deterministically. Repeating a seed is more consistent, although results may differ slightly from v0.0.1.

### Fixed

- **Queue and storage.** Repeated submissions enter the queue together. A failed final database write retries without generating the image again. If no main output survives, the job fails. A partial save stops automatic repetition. Refreshing the gallery can recover files saved before an indexing failure.
- **Live updates.** Reconnecting no longer overwrites newer progress or gallery counts with stale responses. The first progress update starts with the current job's step count. Reordering jobs respects priority groups.
- **Pipeline and gallery.** Switching runs no longer shows another run's cache preview. Replacing a reference or cached output invalidates its stage. Newly added model files are detected even when successive Windows directory updates share a timestamp.
- **ControlNet.** An unusable unit reports why it was skipped while other units continue. Refreshing models discovers newly added ControlNet files. Fun ControlNet-Union units share weights and handle masks and colors more accurately on Qwen-Image 2.1 and Z-Image.
- **Qwen-Image and MOSS-Image.** Reference images reach the correct prompt branches. Qwen image tokens retain their intended order. MOSS releases unused reference caches and reduces attention memory for weighted references.
- **Anima.** Negative prompt weights, style timing, artist mixing and Detail Daemon behave more consistently across sampling passes. Compiled blocks, Sparse Attention and Spectrum better preserve composition.
- **Model loading.** Fixed scaled FP8 conversion, LoRA strength on low-memory systems and stale LoRAs when switching FLUX.1 configurations. Unsupported models report a reason, including through `/sdapi/v1` with HTTP 422.
- **Other fixes.** Missing upscale sources, malformed queue imports, invalid snapshot manifests and oversized training metadata no longer block unrelated work. Wan reports frame rounding and rejects requests beyond the selected preset's limit. Per-request settings stay local to the request.

### Removed

- Fresh installs no longer require `audioop-lts`. The standalone legacy UI recorder keeps its own dependency.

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
