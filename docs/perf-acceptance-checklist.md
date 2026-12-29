# Performance Optimization Acceptance Checklist

Manual sign-off template aligned with [Roadmap §8 (验收标准)](performance-roadmap.zh-CN.md#8-验收标准) and [`tools/perf/score_images.py`](../tools/perf/score_images.py).

Copy the applicable section(s) into the PR description and attach real-checkpoint benchmark logs before merging.

## Run Metadata

- **PR / Branch:** `#___` (`<branch>`)
- **Commit SHA:** `<sha>`
- **Optimization class:** `default_off` / `equivalence` / `image_altering`
- **Real checkpoints tested:** `<checkpoint(s)>`
- **GPUs tested (minimum 2 real GPUs):**
  - [ ] NVIDIA L4 (mandatory; pre-warmed to steady state before timing because of the 72 W power cap)
  - [ ] Second GPU: NVIDIA T4 or NVIDIA A100 (`<specify>`)
- **Benchmark output folders:** `<gpu1_out_dir>`, `<gpu2_out_dir>`

## General Guardrails (All PRs)

- [ ] **No CPU extrapolation:** Speedup numbers come strictly from real checkpoints on two real GPUs (L4 + T4 or A100). Never extrapolate real-GPU speedup from CPU tiny-model runs.
- [ ] **Real-checkpoint logs attached:** Attached `results.jsonl`, `bench_models.py --report` table, and `scores-*.json` from both GPUs.
- [ ] **Interleaved timing & stability:** Ran at least 2 interleaved rounds via `tools/perf/bench_models.py`; round spread is `<= 3%` on every GPU.
- [ ] **Compatibility matrix documented:** Explicitly verified support or automatic fallback (no silent failure) for:
  - [ ] LoRA
  - [ ] ControlNet
  - [ ] img2img
  - [ ] Inpainting
  - [ ] Hires Fix
- [ ] **Reproducibility:** Active acceleration flags and parameters are written into generation infotext.
- [ ] **Cleanup:** Replaced/deprecated modes removed when the new method strictly dominates.
- [ ] **Scope guard:** P3 few-step recipes are tracked separately and excluded from this checklist's new measurement runs.

> **Known harness limitation:** `tools/perf/bench_models.py` saves PNGs only on round 0 (`round_no == 0`), so cross-round image determinism hashing is not yet automated. If determinism across rounds is in question, run a dedicated repeated-seed comparison and record the `score_images.py same` output below.

---

## 1. `default_off` (Default-Off Pixel Parity)

Required for every optimization PR: with the new option left at its default (off), output must be bitwise identical to the pre-change baseline.

```bash
# Use a fresh pair of folders for each GPU and revision pair. Keep the same shell open.
parity_dir=$(mktemp -d) || exit 1
# Omit the feature from request, options, arguments and variant environment in parity-plan.json.
# Clear inherited overrides on both runs. For the adaptive CFG cache, use the following command.
unset REMI_ADAPTIVE_CFG_CACHE
# Run from the previous checkout.
python tools/perf/bench_models.py parity-plan.json "$parity_dir/before"
# Switch to the candidate checkout. Use the same plan, model, prompts, seeds and device.
python tools/perf/bench_models.py parity-plan.json "$parity_dir/after"
python tools/perf/score_images.py same "$parity_dir/after" --reference-out "$parity_dir/before" --reference baseline --variants baseline
```

Use `"variants": {"baseline": {}}` in the parity plan. An explicit off value would hide a change to the default. Reusing old result folders can skip generation entirely. Verify that the prompt IDs and seeds cover the full plan in both output folders. The scorer requires matching, nonempty sets of filenames and records cross-run scores separately from within-run comparisons.

- [ ] Feature is **default-off** (disabled unless explicitly enabled by user setting, request parameter, or environment variable).
- [ ] `max_abs_diff == 0` (worst across all pairs in `scores-same-cross-run.json`): `___`
- [ ] `mean_abs_diff == 0` (worst across all pairs): `___`
- [ ] `exact_match_ratio == 1.0` (worst across all pairs): `___`
- [ ] Reference check: `psnr == 99.000` dB, `ssim == 1.000`, `lpips == 0.000`.
- [ ] Round spread `<= 3%`: L4 `___%`, second GPU `___%`.

---

## 2. `equivalence` (Same-Image Optimizations)

Applies to optimizations intended to preserve composition and image identity (e.g., P2 INT8 ConvRot, P5 step caches, Adaptive CFG Cache `REMI_ADAPTIVE_CFG_CACHE=1`).

```bash
python tools/perf/bench_models.py <plan.json> <out_dir>
python tools/perf/bench_models.py <plan.json> <out_dir> --report
python tools/perf/score_images.py same <out_dir> --device auto
```

- [ ] **Speedup `>= 10%`** (end-to-end request median vs. reference, unless change is trivial):
  - L4: `___x` (`___%` faster, round spread `___%` `<= 3%`)
  - Second GPU (T4 / A100): `___x` (`___%` faster, round spread `___%` `<= 3%`)
- [ ] **Quality parity** (from `scores-same.json`; composition preserved and PSNR not lower than existing equivalent options):
  - `psnr` median / mean / worst: `___ / ___ / ___` dB
  - `ssim` median / mean / worst: `___ / ___ / ___`
  - `lpips` median / mean / worst: `___ / ___ / ___`
  - `max_abs_diff` median / mean / worst: `___ / ___ / ___`
  - `mean_abs_diff` median / mean / worst: `___ / ___ / ___`
  - `exact_match_ratio` median / mean / worst: `___ / ___ / ___`
- [ ] Real-checkpoint logs from both GPUs attached.

---

## 3. `image_altering` (Different-Image Optimizations)

Applies to optimizations that change the sampling trajectory or image pixels (e.g., P1 multi-resolution staged sampling, P4 schedules).

```bash
python tools/perf/bench_models.py <plan.json> <out_dir>
python tools/perf/bench_models.py <plan.json> <out_dir> --report
python tools/perf/score_images.py prompt <out_dir> --device auto   # or --device cuda|mps|cpu
python tools/perf/score_images.py sheet <out_dir> --blind --sheets <out_dir>/review
```

- [ ] **Speedup `>= 10%`** (end-to-end request median vs. reference):
  - L4: `___x` (`___%` faster, round spread `___%` `<= 3%`)
  - Second GPU (T4 / A100): `___x` (`___%` faster, round spread `___%` `<= 3%`)
- [ ] **VLM prompt-score drop `<= 3%`** (from `scores-prompt.json`, `--device <cuda|mps|cpu>`):
  - Reference prompt score (mean / median): `___ / ___`
  - Variant prompt score (mean / median): `___ / ___`
  - Relative drop: `___%` (`<= 3%`)
- [ ] **Blind A/B baseline preference `<= 60%`**:
  - Run-unique `seed` recorded in `<out_dir>/review/key.json`: `___` (pass `--seed <seed>` only to reproduce an existing review set)
  - Reviewer count & total pairs judged: `___` reviewers, `___` pairs
  - Baseline preferred: `___ / ___` (`___%` `<= 60%`)
- [ ] Real-checkpoint logs from both GPUs attached.

---

## Minimal Real-GPU Measurement Instructions (Unmeasured Active Roadmap Items)

> Run each plan below on **two real GPUs**: NVIDIA L4 (pre-warmed) and a second GPU (NVIDIA T4 or NVIDIA A100), using real checkpoints with `rounds >= 2`. Attach `results.jsonl`, the `--report` table, and `scores-*.json` to the PR.

### A. P1 Multi-Resolution Staged Sampling (`image_altering`)

Covers Roadmap P1 validation and the hires-fix CPU/PIL round-trip path in [`modules/processing.py`](../modules/processing.py) (`sample_hr_pass`, lines 1626–1638).

1. Create a plan JSON (example for 1024x1024 baseline vs. 512x512 + 2x Hires Fix 1-step Simple schedule on Anima, FLUX.2 klein base, or Qwen-Image FP8):

   ```json
   {
     "options": {
       "sd_model_checkpoint": "<real-checkpoint-name>"
     },
     "request": {
       "width": 1024,
       "height": 1024,
       "steps": 20,
       "scheduler": "Simple"
     },
     "variants": {
       "baseline": {},
       "p1_multires": {
         "request": {
           "width": 512,
           "height": 512,
           "enable_hr": true,
           "hr_scale": 2.0,
           "hr_upscaler": "R-ESRGAN 4x+",
           "hr_second_pass_steps": 1,
           "denoising_strength": 0.065
         }
       }
     },
     "seeds": [1001, 2002],
     "rounds": 2
   }
   ```

2. Run interleaved timing on L4 (after warmup) and on T4 or A100:

   ```bash
   python tools/perf/bench_models.py p1-plan.json /tmp/bench-p1-l4
   python tools/perf/bench_models.py p1-plan.json /tmp/bench-p1-l4 --report
   ```

3. Score prompt adherence and generate randomized blind A/B sheets (on CUDA, MPS, or CPU):

   ```bash
   python tools/perf/score_images.py prompt /tmp/bench-p1-l4 --device auto
   python tools/perf/score_images.py sheet /tmp/bench-p1-l4 --blind --sheets /tmp/bench-p1-l4/review
   ```

4. Complete Section 1 (`default_off`) and Section 3 (`image_altering`), verifying round spread `<= 3%`, speedup `>= 10%`, VLM prompt-score drop `<= 3%`, and blind A/B baseline preference `<= 60%`.

### B. Adaptive CFG Cache (`REMI_ADAPTIVE_CFG_CACHE=1`, `equivalence`)

Covers [`backend/sampling/adaptive_cfg.py`](../backend/sampling/adaptive_cfg.py) (lines 1–40) on real CFG-guided checkpoints (`cfg_scale > 1`, e.g., Anima, SDXL, or Qwen-Image).

1. For Section 1, copy the options, request, seeds and rounds below into `parity-plan.json` and use only `"variants": {"baseline": {}}`. For Section 2, use the following `adaptive-cfg-plan.json` with explicit off and on groups. Each distinct environment starts a separate server.

   ```json
   {
     "options": {
       "sd_model_checkpoint": "<real-cfg-checkpoint-name>"
     },
     "request": {
       "width": 1024,
       "height": 1024,
       "steps": 25,
       "cfg_scale": 5.0
     },
     "variants": {
       "baseline": {
         "env": {
           "REMI_ADAPTIVE_CFG_CACHE": "0"
         }
       },
       "adaptive_cfg_cache": {
         "env": {
           "REMI_ADAPTIVE_CFG_CACHE": "1"
         }
       }
     },
     "seeds": [1001, 2002],
     "rounds": 2
   }
   ```

2. Run the comparison on each GPU after warmup. Check the server order in the log for each round. If this version of the harness always uses plan order across groups, repeat with the two entries in `variants` reversed and a fresh output folder. Keep `baseline` as the explicit reference for scoring and compare the raw median times for each order.

   ```bash
   python tools/perf/bench_models.py adaptive-cfg-plan.json /tmp/bench-acfg-l4
   python tools/perf/bench_models.py adaptive-cfg-plan.json /tmp/bench-acfg-l4 --report
   ```

3. Score image equivalence and pixel parity:

   ```bash
   python tools/perf/score_images.py same /tmp/bench-acfg-l4 --reference baseline --variants adaptive_cfg_cache --device auto
   ```

4. Complete Section 1 (`default_off`, verifying `REMI_ADAPTIVE_CFG_CACHE` unset produces `max_abs_diff == 0` and `exact_match_ratio == 1.0`) and Section 2 (`equivalence`), verifying round spread `<= 3%`, speedup `>= 10%`, and PSNR/SSIM/LPIPS parity on both GPUs.
