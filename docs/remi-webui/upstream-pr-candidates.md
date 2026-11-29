# In-Tree Runtime Divergence Inventory & Code-Bloat Audit

> **Baseline:** Remi in-tree runtime governance vs historical Forge Neo merge base `5998fb39`
> **Governance check:** `python tools/upstream_forks.py budget [--max-forked N] [--target-diverged N] [--json] [--verbose]`
> **Policy:** [upstream-absorption.md](upstream-absorption.md) · [roadmap-2026-q4.zh-CN.md](../research/roadmap-2026-q4.zh-CN.md)

## Executive Summary

- **Progressive Neo decoupling (zero upstream issues/PRs):** Remi owns and evolves all shared-origin runtime fixes (`remi-runtime-fix`) and architecture hooks (`remi-architecture-hook`) directly in-tree.
- **Automated parity:** `tools/upstream_forks.py budget` enforces 100% parity between `FORKED` (6), `DIVERGED` (52), [upstream-absorption.md §1.2](upstream-absorption.md#12-upstream-bugs-remi-fixes-divergences), and on-disk `test_*.py` pinning tests (**52 / 52** verified), plus 80 CRLF-tracked files (`tools/check_line_endings.py`).
- **Divergence split:** **33 `remi-runtime-fix`** files (security, samplers/schedulers, VAE/OOM, subprocess bounds, atomic persistence, extension teardowns) and **19 `remi-architecture-hook`** files (DiT caches, Anima 2.9B/3.8B, Spectrum seams, MPS hooks, `remi.*` integration).

## Part 1 — Divergence Inventory (52 `DIVERGED` Files)

Authoritative file-by-file rows and pinning tests live in [upstream-absorption.md §1.2](upstream-absorption.md#12-upstream-bugs-remi-fixes-divergences) (UI ports in [§1](upstream-absorption.md#1-where-upstream-files-went)).

| Category | Count | Files & Scope |
|---|---:|---|
| **`remi-runtime-fix` — Core, Security & Engines** | 19 | `modules/images.py` (EXIF path guard), `modules/ngrok.py` (secret redaction), `modules/launch_utils.py` (`shell=False` bounded installers), `modules/config_states.py` (`ext.enabled` restore), `backend/attention.py` (2D/3D/4D bool masks), `k_diffusion/external.py` & `sd_samplers*.py` (flow timesteps, VP/VE rejection, refiner CFG & zero-denoise guard), `sd_vae.py` (CPU `base_vae` backup), `backend/operations.py` & `patcher/vae.py`, `diffusion_engine/{qwen,krea,qwen21}.py` (`blake2b` vision cache, RGBA), `preprocessor_tile.py`, `soft_inpainting.py`, `controlnet/api.py`, `forge_ipadapter.py`. |
| **`remi-runtime-fix` — Extensions & Persistence** | 14 | `modules/styles.py` (atomic CRLF save), `modules/infotext_utils.py` (linear regex, Hires Module paste), `modules/img2img.py` (`try/finally` styles guard), `modules/extras.py` (merger self-overwrite guard), `processing_scripts/refiner.py`, `supported_controlnet.py` (file-stat cache key), `preprocessor_inpaint.py`, `forge_reference.py` (VRAM release), `lib_controllllite.py` (step windows), `controlnet/global_state.py`, `image_stitch.py` (`weakref` + RGBA), `tiled_diffusion.py` (VAE scale + wrapper chain), `lora_schedule/control.py`, `forge_radial.py` (teardown). |
| **`remi-architecture-hook`** | 19 | DiT caches & Spectrum seams (`backend/nn/{krea,qwen21}.py`, `diffusion_engine/zimage.py`), MPS & loader hooks (`backend/{loader,memory_management,operations_mixed_precision}.py`), Anima text/sampling/LoRA (`anima_engine.py`, `sampling_function.py`, `comfy/lora.py`, `sd_forge_lora/networks.py`, `lib_controllllite_anima.py`, `forge_controllllite.py`, `controlnet.py`), and `remi.*` runtime hooks (`modules/{api/api,initialize,options,processing,progress,sd_schedulers}.py`). |

### In-Tree Maintenance Checklist

1. Fix root causes directly in Remi; do not open upstream issues/PRs.
2. Preserve CRLF endings on files listed in `tools/upstream_crlf.txt` (`python tools/check_line_endings.py`).
3. Add a `test_*.py` regression test on disk.
4. Register any new shared-origin divergence in `tools/upstream_forks.py` (`DIVERGED` + `DIVERGED_CLASSIFICATION`) and [upstream-absorption.md §1.2](upstream-absorption.md#12-upstream-bugs-remi-fixes-divergences), then run `python tools/upstream_forks.py budget`.

## Part 2 — Codebase Size & Refactoring Backlog

| Subsystem | Files | Total LOC | Largest File (LOC) | Governance Boundary |
|---|---:|---:|---|---|
| `remi/` | 75 | 20,928 | `remi/networks.py` (1,307) | Remi-owned |
| `webui/src/` (excl. `api/gen/`) | 626 | 71,936 | `mock/fixtures.ts` (842); prod: `canvas/ui/EditorBody.tsx` (761) | Remi-owned |
| `backend/` | 113 | 30,907 | `backend/memory_management.py` (1,590) | Mixed (upstream + Remi DiT) |
| `modules/` & `modules_forge/` (excl. `packages/`) | 122 | 25,555 | `modules/processing.py` (2,013) | Shared-origin (keep diffs small) |
| `extensions-builtin/` (incl. vendored) | 968 | 174,531 | `prompt_workshop.py` (2,511) | Mixed |

### Prioritized Refactoring Targets

- **P0 — Backend DiT deduplication:**
  - Consolidate 5 `backend/nn/*_diffusers.py` files (1,415L: `anima`, `qwen21`, `flux3`, `krea`, `moss`) into shared `backend/nn/diffusers_io.py` + shared Wan-family VAE converter (~450–550L saved; breaks cross-family imports into `anima_diffusers.py`).
  - Slim `backend/nn/dit_registry.py` (890L): replace 29 lazy-import wrappers (115L) with a `_lazy(module, attr)` helper, unify 4 `*_workflow_advice` functions (168L), and hoist duplicated `_tensor_version` (4×) and `_broadcast_ref_batch` (2×) into `backend/nn/_dit_common.py`.
  - Route `dynamic_args.*` checks (`processing.py` 17×, `image_stitch.py` 7×) and `modules_forge/presets.py` parallel dicts through `DiTCapability`.
- **P1 — Split `remi/` & `webui/src/` monoliths and shared primitives:**
  - Split top 5 `remi/` modules (5,046L): `remi/networks.py` (1,307L), `remi/ui/nodes.py` (1,141L), `remi/extensions_admin.py` (922L), `remi/jobs/importers.py` (865L), `remi/jobs/queue.py` (811L); unify duplicated `_main_entry` (3×), `_opts` (4×), `_generation_lock`, `_like_terms`, `_is_image`, `iso`.
  - Deduplicate `webui/src/` primitives: `SearchBox` (3× -> `components/SearchBox.tsx`, matching [frontend.md](frontend.md)), `Thumb` (3× -> `components/FileThumb.tsx`), `clamp` (3×), and `ImageListInput`/`ImageListWidget` (470L). Split `EditorBody.tsx` (761L), `canvas/engine/document.ts` (649L), `json-builder/index.tsx` (627L), `NetworkBrowser.tsx` (600L), and mock `server.ts` (799L).
- **P2 — Extension monoliths & surgical runtime seams:**
  - Modularize Remi-owned extensions: `prompt_workshop.py` (2,511L), `anima_artist_scheduled_mixer.py` (1,269L), `anima_guidance.py` (933L), `lib_stage_scheduler/runtime.py` (851L), `anima_lora_layer_weight.py` (816L).
  - Keep shared runtime monoliths (`processing.py` 2,013L, `memory_management.py` 1,590L, `loader.py` 1,206L) thin by delegating new behavior to `dit_registry.py` or `remi/`; leave vendored `forge_legacy_preprocessors/annotator/` untouched.
