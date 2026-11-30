# Remi Architecture Notes

How Remi's Anima and DiT features hook into the Forge Neo runtime, and deliberate design trade-offs. Read before refactoring any seam below.

## Seams

| Seam | Location | Used by |
|---|---|---|
| Attention modifier chain | `backend/nn/anima_attention.py` (`ANIMA_ATTENTION_MODIFIERS`, `ANIMA_PROJECT_KV`) | NAG |
| Masked attention (falls back to PyTorch SDPA when Sage/Flash is active) | `mask_honouring_attention` (`backend/nn/anima_attention.py`) | FreeFuse concept bias |
| Temporary forward overrides | `modules/forward_override.py` | Regional, Artist Mixer, FreeFuse, DAVE, cross-attention boost, NegPiP (`lib_negpip/anima.py`, `lib_negpip/sd.py`) |
| Per-call block forward pre-hooks (registered inside `model_function_wrapper`, removed in `finally`) | `_block_deltas` (`extensions-builtin/sd_forge_anima_guidance/lib_anima_guidance/modulation.py`) | Modulation (AdaLN-LoRA delta on modulated blocks) |
| `compute_qkv(value_context=...)` / `compute_kv(value_context=...)` (cross-attn) | `backend/nn/anima.py` | NegPiP, FreeFuse, NAG negative K/V via `ANIMA_PROJECT_KV` |
| `model_function_wrapper` chain | `call_model_wrapper` (`modules/anima_support.py`) | Modulation, Regional, FreeFuse, Artist Mixer, DAVE, cross-attention boost, CFG-Zero* zero-init, Spectrum |
| Windowed forward-override patches (clone, gated wrapper, locked per-call overrides + cleanup; `outermost` wraps all inner overrides) | `windowed_override_patch` (`modules/anima_support.py`) | Regional, DAVE (`outermost`), cross-attention boost |
| Generated vs edit reference frames (reference latents follow generated frames along `T`) | `generated_token_frames` / `pad_to_sequence` (`modules/anima_support.py`) | Regional (weight 0 on refs), DAVE (mean over generated only), FreeFuse (routing factor 1, no bias on refs) |
| Spectrum real-forward requests | `modules/spectrum_force.py` | Features Spectrum cannot forecast |
| Replaced-block conditioning signature (`transformer_options["patches_replace"]` keys force history rebuild at switches) | `_replaced_blocks` (`extensions-builtin/sd_forge_spectrum/lib_spectrum/forecaster.py`) | Spectrum vs Skip Layer Guidance (`slg.py`; pinned by `sd_forge_spectrum/tests/test_replaced_blocks.py`) |
| Stateful guidance registry (reset on probe/resolution switches) | `modules/anima_guidance_state.py` | DCW, SMC-CFG, APG, CFG-Zero*, Momentum; reset by FreeFuse and SPEED |
| Active-feature conflict registry | `set_feature_active` / `is_feature_active` (`modules/anima_feature_conflicts.py`) | FreeFuse, Regional, Artist Mixer |
| Online-LoRA reference-counted leases (last release restores user setting) | `acquire_online_lora` / `release_online_lora` (`modules/anima_online_lora.py`) | Stage Scheduler, FreeFuse |
| Post-load validation (runs after checkpoint/VAE overrides load) | `Script.after_model_load` (`modules/scripts.py`) | Hires Guard |
| Guaranteed teardown (runs from `process_images` `finally`) | `Script.cleanup` (`modules/scripts.py`) | Any script mutating global state |
| Infotext paste keys (`str` subclass acting as both key and paste parser) | `PasteKey` / `table_params` (`modules/anima_support.py`) | Artist Mixer, Layer Weight |
| Script-argument validation (`TypeError` on excess/missing args unless defaults exist; `ValueError` on non-finite floats) | `script_arguments` / `require_finite` (`modules/anima_support.py`) | Guidance, Stage Scheduler, Layer Weight, FreeFuse, Regional, Spectrum, Artist Mixer; `require_finite`: Hires Guard, DAVE, xattn boost |
| NaN-safe setting bounds (`clamp(to_float(val, default), low, high)`) | `clamp` / `to_float` (`modules/anima_support.py`) | All Remi panels and libraries |
| Load-time quantization ("Diffusion in Low Bits") | `quantize_on_load` (`backend/nn/anima_quant.py`) | Scaled FP8, INT8 ConvRot |
| DiT capability registry (precision prefixes, quantization, Diffusers/sharded discovery, per-block `torch.compile`, Spectrum seams, advice) | `DiTCapability` / `register_dit_capability` (`backend/nn/dit_registry.py`) | Anima, MOSS-Image, Krea 2, FLUX.3 Klein, Qwen-Image-2.1 (keeps `loader.py`, `sd_models.py`, `comfy/utils.py`, `slg.py` to 1–3 line hooks) |
| Anima depth layouts (28 / 40 / 52 blocks) | `backend/nn/anima_layout.py` | LoRA remapping (`networks.process_anima`), Anima LLLite (`map_blocks`), LoRA scanner, Layer Weight, Stage Scheduler |
| Per-step text conditioning (non-`crossattn` cond keys become `Condition`s; mismatched keys are not batched) | `Anima.semantic_context` (`backend/nn/anima.py`), `compile_conditions` (`backend/sampling/condition.py`), `Qwen06Engine.semantic_inputs` | Anima-3.8B Semantic Connector (`anima_connector.py`, `anima_qwen35.py`), MultiDiffusion tile repeat, NegPiP |
| Text-side control patches (runs before prompt encoding; clears prompt cache on unit changes) | `ControlModelPatcher.process_before_conditioning`, ControlNet `process_batch` | Anima control-LoRA LLM adapter |
| Patch-embedding control hook (forward hook on `x_embedder`, cleaned up after sampling) | `ControlInjection` (`extensions-builtin/sd_forge_controlllite/lib_controllllite/anima_control_lora.py`) | Anima control-LoRA |

## Deliberate trade-offs

- **Keep shared upstream runtime diffs small:** The UI is fully Remi-owned ([upstream-absorption.md](remi-webui/upstream-absorption.md)), while shared runtime files (`backend/loader.py`, `modules/processing.py`, `networks.py`, etc.) use minimal hooks. `Block.forward` locals (`backend/nn/anima.py`) mirror upstream, and 2B->2.9B/3.8B tables are duplicated in `modules/anima_lora_support.py` (pinned by tests). Shared files preserve upstream CRLF line endings via `tools/check_line_endings.py` ([§3](remi-webui/upstream-absorption.md#3-procedure)). Explicitly forked built-ins ([§1.1](remi-webui/upstream-absorption.md#11-built-ins-whose-processing-remi-forked)) are restored after merges via `tools/upstream_forks.py restore`. `/sdapi/v1` parity is enforced by `tools/sdapi_contract.py`.
- **`ModelPatcher.add_patches` wrapping:** Layer Weight, Stage Scheduler, and FreeFuse chain via `backend/patcher/function_chain.py` instead of a new `sd_forge_lora` hook registry to avoid rewriting ~5k lines of GPU-verified bundled extensions.
- **Cross-attention overrides vs modifier chain:** Regional, Artist Mixer, and FreeFuse override cross-attention `forward` directly to swap whole contexts/NegPiP masks and blend outputs; migrating to the modifier chain requires GPU A/B numeric verification.
- **Per-call forward pre-hooks for Modulation:** Forward overrides inside blocks force per-block `torch.compile` into eager mode (`patched_inside` in `sd_forge_compile/anima_block_compile.py`). Pre-hooks trace cleanly in Dynamo without recompiling between calls (`sd_forge_anima_guidance/tests/test_modulation_compile.py`) and leave zero hooks attached when off.
- **NegPiP `compile_conditions` patch:** Matches the bundled Forge NegPiP extension's own design rather than diverging from upstream sampling.
- **NegPiP negative-prompt transfer as a `conditioning_modifiers` entry:** On Anima the negative prompt's negative-weighted text moves from the uncond to the cond rows (`transfer_negative_prompt_negatives` in `lib_negpip/anima.py`); the cond and uncond rows carry same-shaped extra conds so they still batch. It goes on the UNet in `process_before_every_sampling`: processing copies `forge_objects` again after `process_batch`, so a modifier added there never runs.
- **Opt-in prompt rewrites (`modules/prompt_rewrites.py`):** Avoids globally reverting intentional prompt edits from Loopback.
- **Scoped `ScriptAbort`:** Re-raised only in `before_process_batch` (per-batch LoRA validation); other hooks retain upstream's report-and-continue behavior.
- **Intentionally uncached paths:** FreeFuse per-LoRA contributions (Stage Scheduler mutates patch strengths every step) and Spectrum per-call prompt signatures (split cond/uncond branches differ within one step).
