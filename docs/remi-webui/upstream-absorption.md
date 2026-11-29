# Absorbing Forge Neo Updates into Remi

Remi shares Forge Neo's (`neo`) **runtime** (`backend/`, processing pipeline, samplers, model loading, scripts runner, `/sdapi/v1`), while its **UI** is completely replaced by `remi/ui`, `remi/server`, `remi/jobs`, and `webui/` ([architecture.md](architecture.md)).

- **Runtime changes:** Merge via Git, keeping Remi's Anima/DiT hooks ([remi-architecture-notes.md](../remi-architecture-notes.md)).
- **UI changes:** Translate intent into `params()`, `remi.core`, actions, settings, or SPA code; keep upstream Gradio/JS/CSS/HTML files deleted.
- **Sync history:** upstream `neo` absorbed on 2026-10-02 · 2026-10-14 (`46af880c`) · 2026-10-27 (`c6c2b43d`) · 2026-11-18 (`89e2e09d`) · 2026-11-22 (`5998fb39`, the last absorbed commit). Write a sync note for each merge ([§5](#5-sync-note-template)); the notes are maintainer records and are not published.

## 1. Where upstream files went

| Upstream path(s) | In Remi | Action on upstream change |
|---|---|---|
| `backend/**`, `modules_forge/packages/**` | Same files + Remi DiT/Anima/MPS hooks (`dit_registry.py`, `dit_capabilities_ext.py`, `model_capabilities.py`, `dit_control_patch.py`, `operations_mixed_precision.py`) | Merge; keep hooks and run `test_remi_{mps_perf,zimage,ernie,fibo,dit_control_patch}.py` |
| `modules/{processing,sd_*,prompt_parser,images,masking,rng*,devices,upscaler*,*_model,extra_networks}.py`, `textual_inversion/**` | Same files | Merge; preserve hooks in [remi-architecture-notes.md](../remi-architecture-notes.md) |
| `modules/scripts*.py`, `script_callbacks.py`, `txt2img.py`, `img2img.py`, `postprocessing.py`, `infotext_utils.py` | `ui()` & UI callbacks removed -> `params()` layouts, `run_*` named entry points, `requires_capabilities`, linear `re_param_code` | Merge runtime/hook logic; translate new controls/paste fields into `remi/core/forms.py` |
| `modules/{shared_state,errors,call_queue,progress,fifo_lock,extensions,config_states,sysinfo,styles,localization,initialize*,util,profiling}.py`, `modules/api/*`, `modules_forge/*.py` | Same files + Remi hooks (`live_preview_listeners`, `script_errors`, `redact.py`, `extensions_admin.py` git ops, `i18n.py`, `timeout=`, `config_states_dir` under data dir) | Merge; keep Remi hooks/redaction; drop Gradio helpers |
| `modules/shared_options.py`, `modules_forge/shared_options.py`, `shared_items.py`, `shared.py`, `options.py`, `cmd_args.py`, `shared_cmd_options.py`, `presets.py`, `main_entry.py` | Same files (`ui.*` option components; no Gradio types; `remi/core/presets.py` applies presets) | Merge; convert `gr.*` components (§2.2) and translate model-bar UI to SPA |
| `launch.py`, `webui.py`, `modules/launch_utils.py`, `requirements*.txt`, `webui*.{sh,bat}` | No Gradio install; `build_webui()` builds SPA; `requirements.txt` pins `fastapi`/`starlette` past advisories ([security.md](security.md#dependency-advisories)) | Merge installer fixes; drop Gradio; keep Remi security pins (`test_dependencies.py`, `test_dependabot_config.py`) |
| `modules/ui*.py`, `gradio_extensions.py`, `shared_gradio_themes.py`, `modules/web/`, `modules_forge/forge_canvas/**`, `javascript/**`, `script.js`, `style.css`, `html/*` (except `html/licenses.html`) | Deleted -> replaced by `remi/core/*`, `remi/ui/*`, `remi/networks.py`, `remi/extensions_admin.py`, `remi/files.py`, `remi/core/merger.py`, and `webui/src/*` (`ui_extra_networks.py` kept as 3-line alias; `html/licenses.html` feeds `/api/v2/licenses`) | Translate intent (§2), then `git rm` |
| `scripts/*.py`, `modules/processing_scripts/*.py`, `extensions-builtin/*/` | Same folders; `ui()` -> `params()`, `on_ui_tabs` -> `remi.pages`, JS -> SPA/widgets (`mobile` and `prompt-bracket-checker` stay deleted) | Merge `lib_*`/processing **except §1.1 forks**; translate UI (§2.1) |
| `docker/`, `README.md`, `pyproject.toml`, `.github/` | Remi-owned Dockerfiles (pinned PyTorch + SPA build, no upstream `git clone`), docs, lint & CI | Carry over applicable model families/base-image updates by hand ([usage.md](usage.md), [usage.zh-CN.md](usage.zh-CN.md)) |

### 1.1 Built-ins whose processing Remi forked

Remi rewrote or substantially extended these files. Even clean Git merges can overwrite them silently (e.g., upstream editing a file Remi kept minimal). Run `python tools/upstream_forks.py restore` immediately after `git merge` to reset all paths below to Remi's `HEAD`, then port needed upstream fixes selectively with tests and log them in §5 "Adapted for Remi". `FORKED` in `tools/upstream_forks.py` mirrors column 1 (`tests/test_remi_upstream_forks.py`).

| upstream file(s) | Remi's version | seams it relies on ([remi-architecture-notes.md](../remi-architecture-notes.md#seams)) |
|---|---|---|
| `extensions-builtin/sd_forge_spectrum/lib_spectrum/` (`forecaster.py`, `presets.py`, `__init__.py`, Remi's `pass_context.py`, `sea.py` and `modes.py`) and `extensions-builtin/sd_forge_spectrum/scripts/spectrum.py` (its hooks: `process_before_every_sampling`, …) | a fork: per-branch forecasters that rebuild on shape changes and handle cond/uncond split calls, Remi-only `pass_context.py` (the steps and parameters of the pass being sampled: hires, img2img), `sea.py` (the SEA cache-decision metric with per-configuration calibration) and `modes.py` (opt-in TaylorSeer and MagCache forecasting modes), presets and the controls upstream lacks. Upstream's `34022261` "rewrite Spectrum" (after `46af880c`) conflicts in `forecaster.py` and `spectrum.py` and moves `SpectrumNode` into `lib_spectrum/__init__.py`, which merges *cleanly* (Remi's holds only the logger; Remi's `SpectrumNode` stays in `forecaster.py`), so only `upstream_forks.py restore` keeps it out; the 2026-10-14 sync already kept Remi's `forecaster.py` over upstream's shape guard | "Spectrum \"run a real forward\" requests" (`modules/spectrum_force.py`), "`model_function_wrapper` chain", "Script-argument check" (defaults for the controls upstream lacks), "Replaced blocks in a branch's signature" (`_replaced_blocks`: since the 2026-10-27 sync, the block keys of `transformer_options["patches_replace"]` are part of a branch's signature, for Skip Layer Guidance; check Spectrum when upstream changes `modules/processing_scripts/slg.py` or how `patches_replace` is built) |
| `extensions-builtin/sd_forge_compile/scripts/compile.py` (`process_batch` and the compile presets) | upstream's presets plus Remi's "Anima per-block" preset (Remi-only `anima_block_compile.py`), the Windows compiler probe and the eager fallback while a forward override is active | "Temporary forward overrides", "Per-call block forward pre-hooks" (Modulation keeps the compiled blocks) |
| `extensions-builtin/sd_forge_controlnet/lib_controlnet/controlnet_ui/` (deleted in Remi, stays deleted), `extensions-builtin/sd_forge_controlnet/lib_controlnet/infotext.py`, `extensions-builtin/sd_forge_controlnet/lib_controlnet/external_code.py` (infotext and API unit parsing) | the Gradio unit UI is replaced by Remi-only `unit_param.py` / `unit_actions.py` / `openpose.py` / `region_canvas.py`; `infotext.py` parses an entry into unit fields (`parse_unit_fields`) instead of wiring Gradio components; `external_code.py` also reads the A1111 API's `{"image", "mask"}` dict | none (UI port); processing in `lib_controlnet` other than these files merges normally |

```bash
python tools/upstream_forks.py review   # diffstat on FORKED & DIVERGED paths
python tools/upstream_forks.py budget   # verify §1.1/§1.2 parity, categories & pinning tests
```

New forks must be added here and to `FORKED` in the same commit.

### 1.2 Upstream bugs Remi fixes (divergences)

**Policy: deterministic upstream bugs are fixed in Remi and maintained directly in-tree as Remi progressively decouples from Forge Neo; do NOT open issues or submit pull requests to upstream.** Every shared-origin fix carries a pinning test below and a matching `DIVERGED` entry in `tools/upstream_forks.py` (`restore` never touches these files; keep Remi's fix on merge conflicts and re-run the pinning test after every sync).

| upstream file | Remi's fix | pinning test |
|---|---|---|
| `backend/attention.py` | `attention_basic` supports 2D `(Q, K)` and 3D/4D boolean attention masks (such as Qwen-Image-2.1's block-causal prefix mask) in addition to `(B, K)` padding masks; `attention_pytorch` reshapes `(B, K)` padding masks to `(B, 1, 1, K)` instead of `(1, 1, B, K)` | `tests/test_remi_qwen21.py` |
| `backend/diffusion_engine/krea.py` | `_vision_cache` uses `blake2b` content digests + `(shape, dtype)` instead of raw `id()`, clears `ini_latent` / `ref_latents` on `clear_references()`, expands 1-channel references, and exposes `is_krea2_engine`; `encode_vision` takes the Identity Edit `fit` / `grounding_px` and the cache key reads `reference_max_side` with a default | `tests/test_remi_ml_runtime_fixes.py` |
| `backend/diffusion_engine/qwen.py` | `get_learned_conditioning_with_image` formats per-item prompts (`["\n".join([*image_prompts, item]) for item in prompts]`) instead of flattening the whole batch into one prompt | `tests/test_remi_ml_runtime_fixes.py` |
| `backend/diffusion_engine/qwen21.py` | `_vision_cache` uses `blake2b` content digests + `(shape, dtype)` + `reference_max_side` instead of raw `id()`/`data_ptr()`; `encode_vision` preserves 4-channel RGBA to VAE and clears `ini_latent`/`_vision_cache`/`ref_latents` on `clear_references()` | `tests/test_remi_ml_runtime_fixes.py` |
| `backend/diffusion_engine/zimage.py` | `ZImage.clear_references()` and the no-reference conditioning branch reset `dynamic_args.zimage = False` and clear `ref_latents`/caches; registers Z-Image capabilities and Omni/Edit reference hooks | `tests/test_remi_ml_runtime_fixes.py` |
| `backend/loader.py` | falls back `float8_e4m3fn`/`float8_e5m2` `storage_dtype` to `computation_dtype` when `supports_cast(load_device, storage_dtype)` is False (MPS); hosts Remi DiT/Diffusers loading, `anima_quant` on-load quantization, and 3.8B connector validation; a checkpoint's `.yaml` is read as UTF-8 (pinned by `tests/test_remi_platform_fixes.py`); checkpoints it recognises but cannot run (released Bria Fibo 2.0, an unknown Diffusers pipeline) fail with `UnsupportedModelError` naming them (pinned by `tests/test_remi_unsupported_models.py`); routes Bria Fibo 2.0 / FIBO v1 single files and Diffusers folders and FLUX.2 dev (`tests/test_remi_fibo2.py`, `tests/test_remi_fibo1.py`, `tests/test_remi_flux2_dev.py`); tells the FIBO v1 variants apart (FIBO / FIBO 1.5 / Fibo-lite / Fibo-Edit / Fibo-Edit Turbo: `guess.fibo1_variant`, `dynamic_args.fibo1_edit`; `tests/test_remi_fibo1_edit.py`) | `tests/test_remi_ml_runtime_fixes.py` |
| `backend/memory_management.py` | `discard_cuda_async_error` only on CUDA; `mac_version()` is `@functools.lru_cache`d; canonicalizes `mps` vs `mps:0` (including string devices in `is_device_type`) and `_same_device`, exposes `mps_memory_info()`, gates `REMI_MPS_SDPA=1`, and routes unsupported MPS FP8 `cast_to` via CPU | `tests/test_memory_management_oom.py` |
| `backend/nn/ernie.py` | `ErnieImageModel.forward` keeps a bounded per-model RoPE table cache (`_ROPE_CACHE_MAX`), keyed on batch, text length and latent grid, so denoising steps and the CFG pass reuse one table | `tests/test_remi_ernie.py` |
| `backend/nn/krea.py` | `TextFusionBlock` avoids in-place mutation (`x += ...`) of cached Qwen3-VL conditioning tensors across steps; Edit mode broadcasts single-batch reference latents and unpads odd latent dimensions cleanly; `weakref`-guarded caches, SLG replace hook, and `last_input` / `compute_last` Spectrum pre-head seam; Krea 2 Identity Edit (`backend/nn/krea2_edit.py`: fit, grounding, identity strength) (`tests/test_remi_krea2_identity_edit.py`) | `tests/test_remi_krea2.py` |
| `backend/nn/llm/llama.py` | `SmolLM3_3BConfig`: Bria FIBO's text encoder (grouped-query attention, every fourth layer without RoPE via `no_rope_layers`) | `tests/test_remi_fibo1.py` |
| `backend/nn/pixeldit/pid.py` | `PidNet.forward` expands the batch-1 LQ latent to the sampler's batch: batch size 2+ crashed in the gate | `tests/test_remi_batch_references.py` |
| `backend/nn/qwen.py` | Qwen-Image-Edit expands the batch-1 reference latent (`kontext`, `kontext_ids`) to the call's rows before concatenating, as `flux.py` does: batch size 2+ (or merged cond/uncond) crashed | `tests/test_remi_batch_references.py` |
| `backend/nn/qwen21.py` | lossless cross-step block-causal prefix KV cache (with fresh-tensor `torch.equal` lookup, `weakref` weight probes, target odd/even parity key, VRAM budget guard, eager prefill for per-block `torch.compile`) + target RoPE cache, 4D `(1, 1, Q, K)` causal mask, safe reference batch broadcast, and `final_input` / `compute_final` Spectrum pre-head seam | `tests/test_remi_qwen21.py` |
| `backend/operations.py` | `using_forge_operations` restores `(current_device, current_dtype, current_manual_cast_enabled)` on exit (preventing FP8 dtype leaks into later `CausalConv3d` VAEs); `weights_manual_cast` only uses offload streams when moving devices; `fp8_linear` supports arbitrary `>=2D` shapes and deduplicates errors | `tests/test_remi_ml_runtime_fixes.py` |
| `backend/operations_mixed_precision.py` | `_MPSDequantCache` for MPS dequantized weights; `_load_quantized_module`, `Linear._forward`, `linear_input_act`, and `Embedding._forward` (including `weight_function` hooks) dequantize pre-quantized FP8/NVFP4/grouped-INT8 (when `supports_cast` is False) and `TensorWiseINT8Layout` (when `not supports_int8_compute`) weights safely for MPS without `aten::_int_mm` or FP8 errors | `tests/test_remi_ml_runtime_fixes.py` |
| `backend/patcher/vae.py` | `VAE.clone()` copies `upscale_ratio`, `upscale_index_formula`, `downscale_index_formula`, `latent_dim`, and `pad_channel_value`; `is_fibo1` mode: the Wan 2.2 z48 VAE at 16x, 48 channels (`tests/test_remi_fibo1.py`) | `tests/test_remi_ml_runtime_fixes.py` |
| `backend/sampling/sampling_function.py` | `transformer_options["batch_indices"]`: the image rows of a call, for per-image state in model wrappers; on MPS and CPU the cond / uncond chunks are never merged by free memory (`merges_by_free_memory`): "free" there is the system's available RAM, so the same request ran as one batch-2 or two batch-1 calls from run to run and gave a different image (batch-2 kernels round differently in bf16, CFG amplifies it); `on_cfg_denoised` callbacks run through `denoised_callback` in `sampling_function_inner` (`tests/test_remi_cfg_denoised_callbacks.py`) | `tests/test_sampling_batch_indices.py` |
| `backend/text_processing/anima_engine.py` | `BREAK` (the parser's chunk marker) is a space for Anima's single chunk, not the text "BREAK" at weight -1 | `tests/test_anima_text_engine_compat.py` |
| `backend/text_processing/textual_inversion.py` | old A1111 `.pt` embeddings (a `string_to_param` `ParameterDict`) load under torch's `weights_only` default (`torch.serialization.safe_globals`); the image-embed reader uses `np.array(image)` instead of `Image.getdata()` (removed in Pillow 14) | `tests/test_remi_platform_fixes.py` |
| `backend/text_processing/z_image_engine.py` | `encode_omni` encodes each Z-Image-Omni prompt segment on its own (as `ZImageOmniPipeline`) and records segment lengths in `dynamic_args.zimage_segments` | `tests/test_remi_zimage_omni.py` |
| `extensions-builtin/forge_preprocessor_inpaint/scripts/preprocessor_inpaint.py` | inpaint_only with Hires fix: a unit that sat out the hires pass blends with the hires original instead of scaling the image back down; two inpaint_only units each blend with their own image and mask (the state is per unit, not on the one shared preprocessor) | `extensions-builtin/sd_forge_controlnet/tests/test_controlnet_params.py` |
| `extensions-builtin/forge_preprocessor_reference/scripts/forge_reference.py` | an error while recording no longer leaves it recording for every later run; the recorded tensors are released after sampling, and by ControlNet's `cleanup` after an error (`release()`) | `extensions-builtin/sd_forge_controlnet/tests/test_controlnet_params.py` |
| `extensions-builtin/forge_preprocessor_tile/scripts/preprocessor_tile.py` | tile_colorfix scales each row by its own image's sigma (a batch of 2+ failed); colorfix picks the call's image latents by `batch_indices` and repeats them per cond/uncond chunk (batch 2+ with merged cond/uncond crashed; pinned by `extensions-builtin/forge_preprocessor_tile/tests/test_preprocessor_tile.py`) | `extensions-builtin/sd_forge_controlnet/tests/test_controlnet_params.py` |
| `extensions-builtin/sd_forge_controlllite/scripts/forge_controllllite.py` | Anima LLLite follows a Hires checkpoint's DiT, skips one it does not fit, restores after an error, is placed on the original blocks of a 2.9B / 3.8B (`backend/nn/anima_layout.py`) and refuses a depth or width it does not fit by name; the step window counts sampler steps (`sampler_progress`), not forward calls; the mask multiplies a copy of the unit's control image, not the cached one (a soft mask compounded over batches and the hires pass) | `extensions-builtin/sd_forge_controlnet/tests/test_controlnet_params.py` |
| `extensions-builtin/sd_forge_controlnet/lib_controlnet/api.py` | `POST /controlnet/detect` clamps its resolution and thresholds to the preprocessor's sliders as a unit's are (`unit_param.in_sliders`; -1 and a hidden slider's value pass as they are): upstream passed them on as sent, so a resolution of 100000 resized the image to it; an unknown module is the route's own 422 instead of a KeyError (500) | `extensions-builtin/sd_forge_controlnet/tests/test_controlnet_params.py` |
| `extensions-builtin/sd_forge_controlnet/lib_controlnet/global_state.py` | the model list holds only the control models the loaded architecture runs, read from the tensor names (`control_model_family` / `detect_dit_control_family` for `anima` / `qwen21` / `zimage` vs `unet`): upstream filtered by file name, so an SD ControlNet named "depth" was offered for DiT models that ignore it (`tests/test_remi_dit_control_patch.py`) | `extensions-builtin/sd_forge_controlnet/tests/test_controlnet_params.py` |
| `extensions-builtin/sd_forge_controlnet/scripts/controlnet.py` | `cleanup` runs each model's after-sampling hook (a generation that raised no longer keeps LLLite's patch in every later one) and releases a reference preprocessor's recordings; a unit whose control model fails to load is removed from the infotext (it never ran); hires with one resize side at 0 takes the other from the aspect ratio and snaps both like `calculate_target_resolution` (a 0-high control image crashed or silently disabled ControlNet; pinned by `test_controlnet_params.py`) | `extensions-builtin/sd_forge_controlnet/tests/test_controlnet_params.py` |
| `extensions-builtin/sd_forge_controlllite/lib_controllllite/lib_controllllite.py` | LLLite runs in its window of sampler steps (`step_active`; img2img, hires and second-order samplers counted forward calls instead) | `extensions-builtin/sd_forge_controlnet/tests/test_controlnet_params.py` |
| `extensions-builtin/sd_forge_controlllite/lib_controllllite/lib_controllllite_anima.py` | two units on the same Linear restore in any order (the second restore put the first's wrapper back, and the next apply recursed); a control it cannot use on a pass (token count, batch) is reported once per sampling instead of silently doing nothing; sampler-step window as above | `extensions-builtin/sd_forge_controlnet/tests/test_controlnet_params.py` |
| `extensions-builtin/sd_forge_image_stitch/scripts/image_stitch.py` | the encoded references are cached per engine (re-encoded after unload/reload); Qwen-Image-2.1 preserves 4-channel RGBA references and includes alpha in `hash_image` (`tests/test_remi_qwen21.py`); the reference cache key is stored only after encoding succeeds (a failed encode made the next identical run skip the references; pinned by `test_image_stitch_params.py`); the reference cache tuple includes `fibo_do_reference` | `extensions-builtin/sd_forge_image_stitch/tests/test_image_stitch_params.py` |
| `extensions-builtin/sd_forge_ipadapter/lib_ipadapter/IPAdapterPlus.py` | the adapter is a local of the patch call, not `cls.ipadapter`: the last adapter no longer stays on the GPU (outside memory management) until the next IP-Adapter job | `extensions-builtin/sd_forge_ipadapter/tests/test_ipadapter_patcher.py` |
| `extensions-builtin/sd_forge_ipadapter/scripts/forge_ipadapter.py` | `IPAdapterPatcher.try_build_from_state_dict` supports `.safetensors`/`.sft` and flat `ip_adapter.*` dicts via exact `removeprefix` and validates `ip_adapter`/`image_proj` dict structure; `process_before_every_sampling` raises a clear `ValueError` when `cond` is not a preprocessor dict and squeezes `mask` channel dim only on 4D `(B, 1, H, W)` tensors | `extensions-builtin/sd_forge_ipadapter/tests/test_ipadapter_patcher.py` |
| `extensions-builtin/sd_forge_lora/networks.py` | a failed LoRA apply no longer leaves the previous set active; the failure is reported again for the same set without a reload, named by the alias this prompt uses; an Anima LoRA whose depth no block layout maps is reported as failed instead of only logged, and the LoRA cache key includes the inserted-blocks policy (a changed policy reused the old patches) | `extensions-builtin/sd_forge_lora/tests/test_networks_apply_failure.py` |
| `extensions-builtin/sd_forge_lora_schedule/scripts/control.py` | a malformed schedule is rejected whole; before its first point a LoRA takes that point's weight; scans `p.all_prompts`, clears `LoRAControl.mapping` in `postprocess`/`cleanup`, and guards `t2 == t1` / `has_online_lora` | `extensions-builtin/sd_forge_lora_schedule/tests/test_lora_schedule_params.py` |
| `extensions-builtin/sd_forge_multidiffusion/lib_multidiffusion/tiled_diffusion.py` | derives latent scale factor from `vae.downscale_ratio` (with `opt_f`/8 fallback) instead of hardcoding `8` for ControlNet/16x VAEs, and chains prior `model_function_wrapper` hooks; the ControlNet hint cache grows for every unit (2+ units raised IndexError); the last tile row/column sits at the image edge (a column could stay untiled); the overlap clamps against the clamped tile size (pinned by `test_multidiffusion_params.py`) | `extensions-builtin/sd_forge_multidiffusion/tests/test_multidiffusion_params.py` |
| `extensions-builtin/sd_forge_neveroom/scripts/forge_never_oom.py` | the UNet-offload toggle is compared with the global `memory_management.UNET_ALWAYS_OFFLOAD`, not a per-tab copy: turning it on in txt2img and off in img2img now reloads the UNet | `extensions-builtin/sd_forge_neveroom/tests/test_tabs_share_the_offload.py` |
| `extensions-builtin/sd_forge_radial/scripts/forge_radial.py` | Wan's global attention is put back in `cleanup` (no dense last step, or an error, left radial attention for the next Wan run); runs each sample of the batch on its own and rounds the per-frame token count up as Wan pads (merged cond/uncond crashed; pinned by `test_radial_params.py`) | `extensions-builtin/sd_forge_radial/tests/test_radial_params.py` |
| `extensions-builtin/soft-inpainting/scripts/soft_inpainting.py` | `apply_masks` (samples a script already decoded) appends each image's mask; it indexed an empty list (IndexError). No built-in path reaches it today; the overlay/mask state lives on `p` and is reset at the start of `post_sample` (an empty "Only masked" job or ADetailer's inner pass pasted another job's overlay; pinned by `test_soft_inpainting_params.py`) | `extensions-builtin/soft-inpainting/tests/test_soft_inpainting_params.py` |
| `launch.py` | with `--skip-prepare-environment`, `main()` still consumes `tmp/restart` (`launch_utils.clear_restart_marker`): otherwise one UI restart left the marker and every later exit relaunched | `tests/test_remi_platform_fixes.py` |
| `modules/api/api.py` | a pasted value that overflows (`Steps: 1e999`) is ignored; `POST /sdapi/v1/options` holds model picks while generating and validates/rejects frozen/deep settings; `data:image/` parsing avoids unhandled `IndexError`; `verify_url`/`fetch_url_image_bytes` pin public DNS IPs; `get_extensions_list` redacts `ext.remote`; `restart_webui` drains `services.queue`; `text2imgapi`/`img2imgapi` reject unknown `sampler_name`/`sampler_index` with `400 Sampler not found` before `get_sampler_and_scheduler` fallback; `progressapi`/`interruptapi`/`skip`/`stop_webui`/`text2imgapi`/`img2imgapi` guard `shared.state is None` (`503`); `pnginfoapi` sanitizes binary/non-UTF-8 `items` before constructing `PNGInfoResponse`; retired Gradio-era routes (`/file=` included) answer 410 with or without `--nowebui` (`tests/test_remi_server_app.py`) | `tests/test_api_pasted_value.py` |
| `modules/config_states.py` | disambiguates same-second `list_config_states()` keys and skips corrupted/non-finite/out-of-range `created_at` entries safely; `restore_extension_config()` sets `ext.enabled` (not non-existent `ext.disabled`), restores built-in enablement, and preserves disabled built-ins in `shared.opts.disabled_extensions` | `tests/test_remi_config_states_restore.py` |
| `modules/extras.py` | the Merger refuses an output name that is one of the models it reads | `tests/test_remi_merger.py` |
| `modules/images.py` | PNG Info never lets piexif open an EXIF chunk as a file name on the server, and `read_info_from_image` guards non-`bytes` EXIF `UserComment` values and `(ValueError, TypeError)` from `UserComment.load` | `tests/test_remi_security.py` |
| `modules/img2img.py` | a batch image whose infotext fails to parse no longer leaves `infotext_styles` at "Ignore" | `tests/test_img2img_batch_png_info.py` |
| `modules/infotext_utils.py` | pasting "Hires Module 1" ("Built-in", "Use same choices", modules not installed here); a sharded text encoder folder or Diffusers checkpoint folder keeps its dotted name (`FLUX.2-dev`) when pasted | `tests/test_infotext_paste_roundtrip.py` |
| `modules/initialize.py` | Gradio-free initialization; re-runs `extensions.list_extensions()` after `restore_config_state_file()` when restoring; records startup extension script load times via `remi.extensions_admin.record_startup_load_times()`; calls `sd_unet.list_optimizers()` beside `list_unets()` so `on_list_optimizers` callbacks run | `tests/test_remi_config_states_restore.py` |
| `modules/launch_utils.py` | `run_extension_installer` executes `[python, path_installer]` with `shell=False`, `stdin=DEVNULL`, `PIP_NO_INPUT=1`, `GIT_TERMINAL_PROMPT=0`, and bounded process-group timeout cleanup (`REMI_INSTALLER_TIMEOUT`, default `300s`), returning `bool` and reporting failures; `git_pull_recursive` disables terminal prompts and enforces a timeout; `clear_restart_marker()` (shared with `launch.py`); the `--sage` Triton requirement is quoted (`"triton-windows<3.9"`): `run()` uses `shell=True`, where a bare `<` is a stdin redirect (pinned by `tests/test_remi_platform_fixes.py`); the default torch build follows the NVIDIA driver (`nvidia-smi`): cu130 from driver 580, cu126 (same torch 2.14.0 / xformers 0.0.35) below it; `TORCH_INDEX_URL` keeps the cu130 pair (pinned by `tests/test_launch_platform.py`); the SPA build stamp hashes `WEBUI_SOURCES` in POSIX-sorted order with CRLF normalized, the same list `webui/tools/build-stamp.mjs` writes on `pnpm build` (`tests/test_remi_server_runtime.py`) | `tests/test_remi_adversarial.py` |
| `modules/ngrok.py` | a failed `--ngrok` connection names the token by its last 4 characters; the authtoken (also `NGROK_AUTHTOKEN`), the basic-auth credentials and any `--ngrok-options` value under a secret-like name (`auth`, `secret`, `token`, `password`, `key`) are kept out of the printed reason | `tests/test_remi_ngrok_token.py` |
| `modules/options.py` | `Options.save` encodes and verifies JSON before atomic `write_whole` swap with `RLock` synchronization; `cast_value` parses boolean strings; `load` tolerates corrupt/non-dict JSON; `Options.hold_for_run` and `_REPOSITORY_SETTINGS` / `REMI_TEST_HELPER` test isolation guard; the command-line pre-parse uses `paths_internal.split_commandline_args` (Windows backslashes; pinned by `tests/test_remi_platform_fixes.py`) | `tests/test_remi_options_save.py` |
| `modules/paths_internal.py` | `split_commandline_args` splits `COMMANDLINE_ARGS` cmd.exe-style on Windows (quotes group, backslashes stay): POSIX `shlex` turned `D:\models` into `D:models` and failed on `"D:\data\"` | `tests/test_remi_platform_fixes.py` |
| `modules/processing.py` | the prompt cache (the hires conds too, and `close()` 3-slot reset) is cleared after a model reload; edit models clear/restore `ini_latent`; Qwen-Image-2.1 preserves 4-channel RGBA inputs and alpha channels; CFG++ samplers keep negative prompt at CFG 1 (`skips_negative_conds`); `cached_params` includes `fibo_do_reference`, so turning the Fibo reference off re-encodes the prompt (`tests/test_remi_fibo2.py`); img2img hands its inpaint mask to an engine with `set_edit_mask` (Fibo-Edit's native gray mask, `tests/test_remi_fibo1_edit.py`); `Module N` names a sharded text encoder folder whole (`tests/test_infotext_replaced_settings_roundtrip.py`) | `tests/test_prompt_cache_clear.py` |
| `modules/processing_scripts/refiner.py` | `cleanup` puts the base weights back after a generation that raised after the fast swap; `setup` clears `p.refiner_cfg = None` when disabled; hands job LoRA replacements on `p.refiner_lora_replacement` and preserves frozen settings | `tests/test_refiner_switch.py` |
| `modules/progress.py` | Gradio-free `/internal/progress` (`progressapi`) using `remi.realtime.snapshot_preview` and `preview_image_lock` for thread-safe live preview reads and animated image seeks | `tests/test_remi_server_ws.py` |
| `modules/prompt_parser.py` | `is_json_object_prompt`: a prompt that opens with a JSON object (a Fibo VGL caption from the JSON Builder or PUP) skips prompt-editing and `AND` splitting, which broke captions containing `AND`, brackets or colons | `tests/test_remi_fibo2.py` |
| `modules/sd_samplers.py` | `create_sampler` refuses DDIM, PLMS and Kohaku LoNyu Yog on flow-matching models (`prediction_type == "const"`), as `no_sdxl` samplers are refused on SDXL: they assume a VP / VE schedule and garbled Anima's images | `tests/test_flow_sampler_support.py` |
| `modules/sd_samplers_common.py` | `apply_refiner` clears prompt cache and records `"Refiner CFG scale"`; `setup_img2img_steps` guards `denoising_strength <= 0` to return `(requested_steps, 0)` with `steps >= 1` | `tests/test_refiner_switch.py` |
| `modules/sd_samplers_kdiffusion.py` | `sample_img2img` returns `x` directly when `denoising_strength <= 0` or `len(sigma_sched) < 2`, preventing unnecessary noise injection and `sigma_sched[-2]` `IndexError` on `discard_next_to_last_sigma` samplers | `tests/test_remi_ml_runtime_fixes.py` |
| `modules/sd_schedulers.py` | `turbo_scheduler` takes schedule sigmas at indices instead of `predictor.sigma(index)`; `simple_scheduler`, `linear_quadratic`, `kl_optimal`, `ddim_scheduler`, `turbo_scheduler`, and `bong_tangent_scheduler` guard `n <= 0` / `n == 1` / zero `srange` | `tests/test_flow_schedules.py` |
| `modules/sd_unet.py` | `list_optimizers()` runs the `on_list_optimizers` callbacks at startup (called from `initialize`), which upstream never fired | `tests/test_remi_cfg_denoised_callbacks.py` |
| `modules/sd_vae.py` | `store_base_vae` clones tensors off-device to CPU (`detach().cpu().clone()`), guards `None` models, and avoids clobbering `base_vae` across repeated overrides; `reload_vae_weights` tracks `loaded_vae_file` for infotext/`[vae]` filenames and `restore_base_vae` clears it cleanly | `tests/test_remi_ml_runtime_fixes.py` |
| `modules/shared_cmd_options.py` | `--share` no longer makes the server non-local: it opens no tunnel (it only logs a warning), so it must not unlock non-local restrictions | `tests/test_remi_server_startup.py` |
| `modules/styles.py` | `StyleDatabase.save_styles()` uses `RLock` + atomic temp/`fsync`/`os.replace` keeping CRLF; `load_from_csv()` safely handles missing/`None` `name` and missing `prompt`/`text` | `tests/test_remi_styles_save.py` |
| `modules_forge/packages/huggingface_guess/latent.py` | `Fibo1` latent format (Wan 2.2 z48 VAE, 16x, per-channel normalization) for Bria FIBO v1 | `tests/test_remi_fibo1.py` |
| `modules_forge/packages/k_diffusion/external.py` | `ForgeScheduleLinker.get_sigmas` (the "Uniform" scheduler) spaces the predictor's own timesteps between sigma_max and sigma_min instead of the indices 999..0: a flow predictor's timesteps are not the indices (Anima's run to 1), and its images came out black | `tests/test_flow_schedules.py` |
| `modules_forge/packages/comfy/lora.py` | `model_lora_keys_unet` / `model_lora_keys_clip` take a fresh key map per call: the shared `key_map={}` default kept every earlier model's keys (a 3.8B's blocks 28-51 matched on a 2B); dispatches Anima / MOSS / Krea 2 / FLUX.3 / Qwen-Image-2.1 / Bria FIBO v1 multi-trainer LoRA key maps (FIBO v1: `tests/test_remi_fibo1_edit.py`) | `tests/test_anima_lora_formats.py` |
| `modules_forge/shared.py` | `--disable-preset`, `--sort-preset` and the ControlNet folder flags are registered in `modules/cmd_args.py`, so `--help` lists them and the launcher parser accepts them | `tests/test_launch_help.py` |
| `modules_forge/supported_controlnet.py` | the built ControlNet cache is keyed on the file's contents (real path, mtime, size) and the dtypes, not the path (a replaced file kept its old weights until a restart); the setting's 0 caches nothing | `tests/test_controlnet_model_cache.py` |
| `scripts/postprocessing_upscale.py` | the upscale cache key hashes `np.asarray(image)` plus size and mode instead of `Image.getdata()` (removed in Pillow 14) | `tests/test_remi_platform_fixes.py` |
| `webui-user.bat` | `cd /d "%~dp0"` first, so a shortcut or "Run as administrator" (started in `System32`) finds `webui.bat` | `tests/test_remi_platform_fixes.py` |
| `webui.bat` | `cd /d "%~dp0"` first (relative `tmp/`, `launch.py` and the restart marker); an empty `tmp\stderr.txt` ends at `:endofscript` instead of looping on `:show_stderr` forever; with no explicit `PYTHON` and a default `python` that is not 3.13, creates the venv with `uv venv --python 3.13 --seed` as `webui.sh` does | `tests/test_remi_platform_fixes.py` |

## 2. Translating each kind of change

- **2.1 Script `ui()` change:** Mirror the processing hook's positional arg order in `params()` (`param_order` if visual order differs; see [extension-guide.md §14](extension-guide.md#14-porting-an-a1111--forge-extension)), update `assert_matches_snapshot(..., changes=...)`, and add `zh_CN` strings.
- **2.2 Settings (`shared_options.py`):** Map `gr.Checkbox` -> `ui.Toggle`, `gr.Slider` -> `ui.Slider`, `gr.Number` -> `ui.Number`, `gr.Textbox` -> `ui.Text`, `gr.Dropdown`/`gr.Radio` -> `ui.Choice`, `DropdownMulti`/`CheckboxGroup` -> `ui.MultiChoice`, `gr.ColorPicker` -> `ui.Color`, and `gr.HTML`/`OptionHTML` -> `OptionMarkdown` (`ui.Markdown`; `test_remi_ui_schema.py` forbids core `html` nodes). Add SPA-consumed keys to bootstrap `options` in `remi/server/routes/core.py`.
- **2.3 Core generation forms (`modules/ui.py`):** Update `remi/core/forms.py` (`check_core`), `remi/core/tabs.py`, and `INFOTEXT_API_FIELDS` (`modules/api/api.py`), then regenerate `python webui/tools/dump_schemas.py`, `python tools/dump_settings.py`, and `python tools/export_openapi.py` + `pnpm gen:api` ([frontend.md](frontend.md#scripts), [API layer](frontend.md#api-layer-srcapi)).
- **2.4 JS / CSS:** Map to the replacing SPA feature via §1; ignore cosmetic upstream CSS.

### 2.5 A new built-in extension upstream

Before merging, record the upstream `ui()` snapshot using an isolated Gradio-era interpreter derived via `record_legacy_ui.py --requirements` ([extension-guide.md §13](extension-guide.md#13-testing)):

```bash
tools/legacy_ui_env.sh                                           # one-time build of ../remi-gradio-env + --self-test
../remi-gradio-env/bin/python tools/record_legacy_ui.py \
  extensions-builtin/<ext>/scripts/<script>.py --script-rev upstream/neo
```

Port to `params()` / `remi.pages` / widgets, add `zh_CN` strings and parity tests, register the fixture in `tools/legacy_ui_recordings.py`, and document it in the extension's README. (Tab-only / JS-only extensions or scripts without `ui()` need no snapshot.) New model families, samplers, schedulers, and `forge_preset` defaults merge directly and surface via `/api/v2/models`.

## 3. Procedure

```bash
git remote add upstream https://github.com/Haoming02/sd-webui-forge-classic.git  # once
git fetch upstream && BASE=$(git merge-base HEAD upstream/neo)
git log --oneline --no-merges "$BASE"..upstream/neo
python tools/upstream_forks.py review   # inspect §1.1 forks & §1.2 divergences first
```

1. **Snapshot new upstream scripts** with `ui()` using `--script-rev upstream/neo` (§2.5).
2. **Merge and restore forks:**
   ```bash
   git switch -c sync/neo-$(date +%Y-%m-%d)
   git merge --no-ff --no-commit upstream/neo
   python tools/upstream_forks.py restore            # reset §1.1 forks immediately (even clean merges!)
   git status --short | grep '^DU'                   # upstream UI edits -> translate (§2), then git rm
   git diff --name-only --diff-filter=U              # resolve conflicts keeping Remi hooks
   ```
3. **Verify hygiene & contracts:**
   ```bash
   git grep -nE '^(<<<<<<<|>>>>>>>) '                # must print nothing
   ruff check . --select TID251 --output-format concise  # zero Gradio imports
   python tools/check_line_endings.py                # preserve upstream CRLF (--fix repairs)
   python tools/sdapi_contract.py --rev upstream/neo # update LAST_ABSORBED when committing
   python tools/upstream_forks.py budget             # 100% FORKED/DIVERGED/pinning-test parity
   ```
4. **Test, commit, and refresh CRLF list:** Run `tools/check.sh` + `tools/smoke_real.py`, write the sync note (§5), commit the merge, then update `tools/upstream_crlf.txt` via `python tools/check_line_endings.py --update`.

## 4. Checklist

- [ ] Every `$BASE..upstream/neo` commit classified (merge / translate / skip) in the sync note.
- [ ] `tools/upstream_forks.py restore` ran right after `git merge`; §1.1 ports tested; §1.2 pinning tests pass; `budget` green.
- [ ] Zero Gradio imports (`TID251`), zero leftover `DU`/UI files, CRLF preserved (`check_line_endings.py --update`).
- [ ] New `ui()`/settings/core params translated, `zh_CN` updated, schema/OpenAPI fixtures regenerated, `sdapi_contract.py` & `LAST_ABSORBED` updated.
- [ ] `tools/check.sh` and `tools/smoke_real.py` green; `docs/upstream-sync-YYYY-MM-DD.md` written.

## 5. Sync note template

Copy into `docs/upstream-sync-YYYY-MM-DD.md`:

```markdown
# Remi upstream sync — YYYY-MM-DD

Merges Forge Neo `neo` at [`<short sha>`](https://github.com/Haoming02/sd-webui-forge-classic/commit/<full sha>) into `remi` (previous base `<short sha>`).

## Integrated as upstream
| Upstream commit | Change |
|---|---|

## Translated into the Remi UI
| Upstream commit / file | Remi change |
|---|---|

## Adapted for Remi
| File | Resolution |
|---|---|

## Skipped
| Upstream commit | Why |
|---|---|

## Validation
`tools/check.sh` (all steps), `tools/smoke_real.py` on <machine> (parity vs <baseline>).
```
