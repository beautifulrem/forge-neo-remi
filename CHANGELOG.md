# Changelog

Remi's releases, newest first. Formal releases are tagged `vX.Y.Z` and published on the [Releases page](https://github.com/beautifulrem/forge-neo-remi/releases); while the stage in brackets reads *alpha*, expect changes between versions. The `remi` tip is also published as a single **Nightly** prerelease (`vX.Y.Z-nightly.N`) once its push checks pass, never marked as the latest release. Updating, switching channel and rolling back: [usage guide](docs/remi-webui/usage.md#updating-and-rolling-back). How releases are made: [releasing.md](docs/remi-webui/releasing.md).

Add user-visible changes under **Unreleased** as they land (Added, Changed, Fixed, Removed; **Upgrade notes** for anything a user must do: a changed launch option, a data migration, a model to download again).

## Unreleased

### Changed

- **Nightly**: each new prerelease replaces the previous Nightly after it is published. Formal releases are unchanged.

### Added

- **Stable Diffusion 3.5 and SD3**: SD 3.5 Large, 4-step Large Turbo, 3.5 Medium (with its Skip Layer Guidance) and SD3 Medium, as single files with or without bundled text encoders, with separate `clip_l` / `clip_g` / `t5xxl` (T5 optional: without it its tokens are zeros, as in the reference pipeline), Diffusers folders, FP8 and GGUF. An API request without a Shift runs at the model cards' 3. The weights are under the Stability AI Community License.
- **Qwen-Image-Edit 2509 and 2511**: up to three reference images, single files or Diffusers folders (Qwen-Image Diffusers folders load too), Lightning LoRAs and lightx2v scaled FP8 merges. The 2511 model embeds its references at timestep 0, found from the file's marker, its metadata or its name; **[Qwen-Image-Edit] Reference Timestep** overrides that. **[Qwen-Image] Shift** sets μ of the shifted sigmas.
- **Repeatable results** for SVDQuant (Nunchaku): one seed gives the same Z-Image, Qwen-Image or FLUX.1 image on every run. **Auto** (default) runs it where it costs little: Qwen-Image and Z-Image, and FLUX.1 when CPU Offload and Use Pinned Memory are both on; **On** and **Off** force it. The infotext names the engine used.
- **Radial Attention** on Wan: `--sparge` installs its SpargeAttn kernel (a source build takes about 20 minutes); a clip too short to speed up says so in the job and the infotext.
- **Anima reference control-LoRA**: CabalResearch's Anima Scribble+Canny control-LoRA runs as a ControlNet unit (it was listed as nothing, or loaded as a plain LoRA that did nothing).
- **FLUX.1 Fill, Depth and Canny [dev]**: Fill inpaints through img2img Inpaint and outpaints through Resize mode **Resize and Fill** (or the API with a padded image and mask); Depth and Canny take their control image from a ControlNet unit whose Model is **None**, as does FLUX.1 [dev] with the FLUX.1-Depth-dev-lora / FLUX.1-Canny-dev-lora LoRA (fp8, GGUF, low VRAM, on-the-fly LoRA and Nunchaku SVDQ). Single files, GGUF and Diffusers folders load. A unit the loaded model cannot take is skipped with a note in the generation info and in a `/api/v2/jobs` job's warnings ([usage guide](docs/remi-webui/usage.md#dit-families-controlnet-union--acceleration)). The weights are under the FLUX.1 [dev] Non-Commercial licence.
- **Isolated worker processes**: `--worker-process` runs queued generations in a supervised Forge subprocess, `--worker-gpus 0,1` in one per listed GPU, and `--worker-mlx` adds an Apple Silicon MLX sidecar for FLUX.1 `schnell` / `dev` — a job opts in per request with `"mlx_model"` on `POST /api/v2/jobs` (basic txt2img fields only; never an automatic route; the sidecar needs the `mflux-generate` command). Workers boot lazily on the first job, report their own progress and previews, and register their outputs themselves, so a crash fails the job instead of the server. `--worker-gpus` with `--cpu` is refused at launch.
- **MOSS-Image references and control**: **Settings → [Moss-Image] Reference Method** (`ai-toolkit` vision + ref latents, `Moss-Image-Edit` ref latents, `Vision Only`), plus **Vision Size**, **Reference Strength**, **Cache Reference KV** and **Pass Vision to Negative Prompt**; the official Color/Depth Control (`moss_image_color_depth_control.safetensors`) runs as a ControlNet unit.
- **Partial output storage**: if every expected main output fails, the job fails; a partial save keeps the usable outputs with warnings and a forever job stops re-queueing instead of repeating the run. After an index failure, refreshing the outputs rediscovers files already written in the output folders. Separately, `GET /api/v2/queue/storage` and `queue.storage_pending` identify jobs retrying their terminal database write after a store failure — storage, not inference. `job.failed` events now carry the outputs that were still saved.
- **Pipeline run controls**: **Run pipeline** reruns the open run, **New run** detaches the same stages into a fresh run, and **Run from stage N** forces the suffix past the stage cache (also `from_stage` on `POST /api/v2/chains/preview`); cache counts the server did not confirm show an **Estimate** prefix. Generation stages on a worker pool intentionally never consult the stage cache.

### Fixed

- **Queue API**: bulk reordering keeps each selected job in a slot from its own priority group, so unlisted jobs stay put.
- **Files and gallery**: after a SQLite commit fails, these stores roll back the failed transaction so later writes can succeed without restarting Remi.
- **Pipeline cache preview**: switching runs no longer shows the previous run's cache preview while the selected run's plan loads.
- **Prompt Queue import**: a malformed items list no longer breaks the list of import sources, and importing that file reports an error instead of appearing to succeed.
- **Gallery**: overlapping refreshes no longer let an older response replace newer results or counts.
- **Data snapshots**: malformed backup manifests no longer block listing or upgrades, and their folders are left untouched.
- **Networks**: copying a random prompt from model metadata now reports clipboard failures.
- **Live progress**: a queue-status response from before a WebSocket reconnect no longer clears newer job progress.
- **Networks**: oversized numbers in model metadata no longer break training summaries or preferred-weight validation.
- **Models Remi does not run yet are refused by name**: LongCat-Image and Ovis-Image (read as FLUX.1 before), Chroma1-Radiance (read as Chroma), Qwen-Image-Layered and Mage-Flow (read as Qwen-Image), NewBie-Image (read as Neta Lumina), Ming-Image (read as Z-Image; the Design DiT is told by its missing pad tokens even without metadata, in a single file or inclusionAI's Diffusers folder), Wan 2.2 Animate, Wan Animate 2, S2V and Wan-Dancer (read as Wan 2.1 text- or image-to-video) and a Cosmos-Predict2 or other Anima DiT without its LLM adapter (which ran with an uninitialized adapter) now stop with an error naming them, like the Wan variants in the [roadmap](ROADMAP.md). Cosmos-Predict2 14B and Video2World, HiDream-I1 / E1, Ideogram 4, MiniMax-H3, OmniGen2, Boogu-Image, HunyuanImage 2.1, HunyuanVideo, Kandinsky 5, LTX-2, PixArt-Sigma, Sana, AuraFlow and FLUX.1 Redux are named too, instead of "Failed to recognize model" or a bare assertion.
- **SVDQuant (Nunchaku)**: Qwen-Image applies its adaLN scale once (it was applied twice, three times as far from bf16); a Qwen-Image LoRA with separate q / k / v scales each by its own rank (attention got a third of the LoRA); changing LoRAs on a FLUX.1 file no longer keeps the previous LoRA (or a Depth / Canny LoRA) in later images; an INT4 FLUX.1 file on an RTX 50 is refused by name instead of an internal error; the launcher's install hint matches the NVIDIA driver.
- **Refused models over `/sdapi`**: a model Remi cannot load answers 422 with its reason instead of a generic 500.
- **Qwen-Image-Edit matches QwenImageEditPlusPipeline**: the prompt template, image labels, resizing and rope positions of the reference images; the negative prompt sees the reference images; true CFG is rescaled per token (Qwen-Image text-to-image too); Qwen2.5-VL's image tokens reach the language model in raster order (they were shuffled by attention window).
- **Scaled FP8 checkpoints**: every `scaled_fp8` component is converted (the T5 bundled in `sd3.5_large_fp8_scaled` ran unscaled before).
- **API setting overrides**: overriding a setting still at its default (e.g. the Qwen-Image Shift) no longer changes it for later requests.
- **Wan frame counts**: a frame count past the UI preset's bound is refused with the preset named, instead of being cut silently; Wan says when it rounds to 4n + 1.
- **NegPiP on Anima**: a negative weight acts by its size in both prompts (Anima normalizes keys, so a negative token's weight never reached attention). A negative weight in the negative prompt brings the colour or feature in at about SDXL's strength around -2 (weaker at -1.5, stronger at -2.5). The 4/3 key gain follows the LLM adapter in use (Anima-2.9B's adapter, also inside 3.8B or chosen as a separate file), not the block count.
- **Detail Daemon on flow models**: whether the model's input is scaled to the told sigma follows its family. Anima and Qwen-Image are scaled in every pass, so on Anima + adds detail and - smooths in txt2img and Hires (where + used to wash the image out and - burn it in); Z-Image, FLUX.1 and Lumina 2 keep the told sigma alone, whatever the prompt. A flow model of another family measures it at the start of each pass (three extra model calls), a rough guide that can change with the prompt; FreeFuse ignores the measuring calls.
- **Anima style and artist rows**: the style stage runs from 0.05 and holds (a style LoRA's look is set in the first tenth on Anima); a ban on it blocks 0-0.40; an Artist Mixer API row without a curve holds, as a new panel row does.
- **Anima per-block compile, Sparse Attention and Spectrum**: compiled blocks keep the fused adaLN and run the same graph in any job order; Sparse Attention and Spectrum defaults keep the composition.
- **Image Stitch**: a reference and its recoloured copy of the same brightness are no longer the same cache entry.
- **Upscale jobs**: a job whose source image is gone fails cleanly instead of breaking later txt2img jobs in the same worker.
- **ControlNet units that cannot run**: a unit whose model is missing, is no control model, is made for another family, names an unknown preprocessor, or fails while sampling is skipped; the other units still run and the job carries a warning naming the unit and the reason (also in `/sdapi/v1` `info.comments`). Before, the job finished without control and without a word.
- **ControlNet model list**: a file added to `models/ControlNet` while the server runs is listed after any model refresh, and a unit naming a model the list lacks rescans the folder. A unit's infotext writes enum options as the UI shows them (`Both`, not `HiResFixOption.BOTH`).
- **Fun ControlNet-Union (Qwen-Image 2.1, Z-Image)**: units on the same file share one copy of its weights (two Qwen-Image 2.1 units ran 8.4 s/it, now 5.9); the control model and its hints get VRAM before they run (24 GB cards ran out of memory); a unit turns Qwen-Image 2.1's Enable Reference off for its job, so the control map and the inpaint prompt steer the image; a unit with no image of its own in inpaint is VideoX-Fun's pure inpaint instead of redrawing the masked content; a Z-Image 2.x unit fills its inpaint channels with a mid-grey image, as the model was trained; the inpaint mask is cut at half and taken to the latent grid without blending, as in VideoX-Fun. Two or more Z-Image units act on the image tokens only, as in ComfyUI (they also pushed the caption tokens, which gave colour casts); one unit stays as in VideoX-Fun.
- **inpaint_only on flow models**: the kept region is noised as a flow model samples (Z-Image 2.1 filled the mask with a flat grey box); on Qwen-Image 2.1 an RGB image is encoded with its RGBA VAE, so inpaint_only and tile_colorfix run.
- **Low VRAM with a LoRA**: a LoRA on a layer streamed from system memory (`--lowvram`, or a model larger than the free VRAM) now merges exactly as on a layer kept in VRAM, so how much of the model fits no longer changes the image (before, the same LoRA gave a slightly different image at every split).
- **img2img, inpaint and FLUX.1 Fill repeat**: the VAE encodes an image to the mean of its latent distribution (as ComfyUI does) instead of adding noise from an unseeded generator, so the same request with the same seed gives the same image whatever ran before it. Images from these modes differ very slightly from earlier versions.

### Removed

- **Install dependencies**: fresh installs no longer pull in the unused `audioop-lts` backport. The standalone legacy Gradio recorder keeps its own pin.

### Upgrade notes

- **The `stable` branch is retired**: releases are published as `vX.Y.Z` tags on `remi` instead. An installation tracking `stable` no longer gets updates — run `git fetch origin --tags`, then `git switch --detach <tag>` with the tag of the [latest release](https://github.com/beautifulrem/forge-neo-remi/releases/latest). Later updates repeat the same two commands with the newer tag.
- **Data generation 2**: this version writes `remi-data/` as data generation 2 — a queued job's `mlx_model` worker route is now honoured (generation 1 would have run such a job on Forge), and the pipeline stage cache gains the column that pins each cached stage to its output files. On first start the databases and `config.json` are snapshotted into `remi-data/backups/` automatically, before the migration runs — updating needs no action. The stage-hash format also moved to v4 and older cached stages carry no confirmed identities, so the first pipeline run after updating recomputes them once (a cold miss, not lost history). To roll back past this generation: stop the server, then list and restore a snapshot with the **newer** code — `python -m remi.data_version [--data-dir DIR] list` and `python -m remi.data_version restore NAME`. Restoring puts back the pre-upgrade databases (it does not restore media files), and a Remi older than generation 2 refuses the data rather than silently downgrading it.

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
