# Real-GPU A/B Verification Plans

Status: **Real-GPU runs on L4 and A100/T4 are pending.** Do not extrapolate real-GPU speed or quality from CPU runs or synthetic models such as `tools/perf/bench_accel_suite.py` (`docs/remi-webui/testing.md`). `--fast-fp8` remains `False` by default in `backend/args.py`, and `REMI_ADAPTIVE_CFG_CACHE` remains default-off (`0` or unset) until the real-GPU A/B matrices pass all acceptance gates below.

## FP8 Plans (`equivalent`)

Both plans run at `1024x1024`, fixed seeds `[1001, 2002]`, `2` interleaved rounds over `tools/perf/prompts.json`, comparing six precision variants (each isolated into its own server group so `--fast-fp8` flags and `forge_unet_storage_dtype` options never bleed across runs):

- `tools/perf/plans/fp8_ab_zimage_turbo.json`: Z-Image Turbo, 8 steps, CFG 1.0
- `tools/perf/plans/fp8_ab_anima.json`: Anima, 30 steps, CFG 4.0

Variants per plan:

| Variant | `forge_unet_storage_dtype` | Launch args | Role |
| --- | --- | --- | --- |
| `bf16_ref` | `Automatic` | none | Full-precision reference baseline |
| `fp8_plain_off` | `float8-e4m3fn` | none | Plain FP8 with `--fast-fp8` off (dequant-to-BF16 guardrail) |
| `fp8_plain_on` | `float8-e4m3fn` | `["--fast-fp8"]` | Plain FP8 with `--fast-fp8` on |
| `fp8_scaled_off` | `float8-e4m3fn (scaled)` | none | Scaled FP8 with `--fast-fp8` off (dequant-to-BF16 guardrail) |
| `fp8_scaled_on` | `float8-e4m3fn (scaled)` | `["--fast-fp8"]` | Scaled FP8 with `--fast-fp8` on |
| `int8_convrot` | `int8 (ConvRot)` | `["--enable-triton-backend"]` | Verified low-bit comparison baseline (CUDA 13 or Triton INT8 GEMM on SM 8.0+) |

Adjust `options.sd_model_checkpoint` (and `options.forge_additional_modules` if your checkpoints store VAE/text encoders separately) to match the local checkpoint filenames on the target GPU host before running.

## Adaptive CFG Plan (`image_altering`)

- `tools/perf/plans/adaptive_cfg_ab_anima.json`: **Image-altering acceptance plan** (`gate_mode: "altering"`) for `REMI_ADAPTIVE_CFG_CACHE=1` on Anima (`1024x1024`, 30 steps, CFG 4.0, seeds `[1001, 2002]`, `2` interleaved rounds).

`REMI_ADAPTIVE_CFG_CACHE=1` reconstructs skipped unconditional passes using FasterCache 2D FFT frequency compensation (`backend/sampling/adaptive_cfg.py`), which alters output pixels and therefore must be evaluated as an **image-altering** optimization (VLM prompt adherence + blind A/B review), not merely as pixel-equivalent. It requires real GPU checkpoints on **NVIDIA L4** plus a second real GPU (**T4 or A100**); **do not extrapolate real-GPU speedup or quality from CPU or synthetic models**.

Variants:

| Variant | Environment | Role |
| --- | --- | --- |
| `baseline` | `REMI_ADAPTIVE_CFG_CACHE=0` | Uncached CFG reference baseline |
| `adaptive_cfg_on` | `REMI_ADAPTIVE_CFG_CACHE=1` | Adaptive CFG Cache with per-request `adaptive_cfg` telemetry (`total_steps`, `uncond_skipped`, `skip_ratio`) |

## Execution Commands

Run on **L4 (Ada, SM 8.9)** and **A100 (Ampere, SM 8.0)** (or **T4** as the second GPU for Adaptive CFG) separately (use a fresh output directory per GPU and model):

```sh
# Z-Image Turbo (FP8, equivalent gate)
python tools/perf/bench_models.py tools/perf/plans/fp8_ab_zimage_turbo.json /tmp/fp8-ab-l4-zimage
python tools/perf/bench_models.py tools/perf/plans/fp8_ab_zimage_turbo.json /tmp/fp8-ab-l4-zimage --report --strict-gate
python tools/perf/score_images.py same /tmp/fp8-ab-l4-zimage
python tools/perf/score_images.py gate /tmp/fp8-ab-l4-zimage --gate-mode equivalent

# Anima (FP8, equivalent gate)
python tools/perf/bench_models.py tools/perf/plans/fp8_ab_anima.json /tmp/fp8-ab-l4-anima
python tools/perf/bench_models.py tools/perf/plans/fp8_ab_anima.json /tmp/fp8-ab-l4-anima --report --strict-gate
python tools/perf/score_images.py same /tmp/fp8-ab-l4-anima
python tools/perf/score_images.py gate /tmp/fp8-ab-l4-anima --gate-mode equivalent

# Anima (Adaptive CFG Cache, image-altering gate)
python tools/perf/bench_models.py tools/perf/plans/adaptive_cfg_ab_anima.json /tmp/acfg-ab-l4-anima
python tools/perf/bench_models.py tools/perf/plans/adaptive_cfg_ab_anima.json /tmp/acfg-ab-l4-anima --report --strict-gate
python tools/perf/score_images.py prompt /tmp/acfg-ab-l4-anima --device auto
python tools/perf/score_images.py sheet /tmp/acfg-ab-l4-anima --blind --sheets /tmp/acfg-ab-l4-anima/review
python tools/perf/score_images.py gate /tmp/acfg-ab-l4-anima --gate-mode altering
```

Each `bench_models.py --report` output captures all eight stage timings (`text`, `load`, `dit`, `vae_encode`, `vae_decode`, `upscale`, `save`, `other`), median per-step DiT latency (`dit_steps`), `peak_mb`, `Quant mode` (`fp8_mode` — the load-time selected DiT FP8 operation class/mode such as `native_fp8` / `dequant_bf16` / `dequant_fp16`, and `int8:<backend>` / `int8:unsupported` / `int8:unverified`), `rowwise_fallback_count`, and (when `REMI_ADAPTIVE_CFG_CACHE=1` is active) `Adaptive CFG skip` (`uncond_skipped/total_steps (skip_ratio%)`). Every round records a decoded RGB pixel `image_sha256` digest in `results.jsonl`; pass `--save-all-rounds` to persist `images/<variant>/round-<r>/` PNGs when debugging a cross-round mismatch. Note that for plain FP8 (`ForgeOperationsFP8`), `fp8_mode="native_fp8"` reflects the selected operation class at DiT load time; individual layers with LoRA `weight_function`/`bias_function` patches or non-FP8 weights still execute via the dequantized path and do not increment `rowwise_fallback_count` (which tracks `_rowwise_fp8_linear` `scaled_mm` fallbacks).

## GPU-Specific Expectations

- **L4 (Ada, SM 8.9):** `supports_fp8_compute` is `True`. `fp8_plain_on` and `fp8_scaled_on` should record `fp8_mode="native_fp8"`, while `fp8_plain_off` and `fp8_scaled_off` record `fp8_mode="dequant_bf16"` (or `dequant_fp16` if `--fast-fp16` is set) and log the `--fast-fp8 is disabled` guardrail warning.
- **A100 (Ampere, SM 8.0):** `supports_fp8_compute` in `backend/memory_management.py` returns `False` on SM 8.0. All FP8 variants record `fp8_mode="dequant_bf16"` (or the active compute dtype's `dequant_*` mode): `fp8_plain_off` and `fp8_scaled_off` log the `--fast-fp8 is disabled` guardrail warning, while `fp8_plain_on` and `fp8_scaled_on` log the `supports_fp8_compute is false` guardrail warning. A100 runs therefore validate fallback telemetry, VRAM savings (`peak_mb`), and `int8 (ConvRot)` contrast rather than native FP8 Tensor Core compute.
- **INT8 baseline verification (`int8_convrot`):** Confirm `Quant mode` reports an active backend (`int8:cuda` or `int8:triton`, enabled via `--enable-triton-backend` on CUDA 12). If the host lacks INT8 GEMM, `backend/nn/anima_quant.py` falls back to full precision and `bench_models.py` marks the rows `int8:unsupported` with a report warning; the speed-up column stays blank (`-`) for unsupported or unverified rows. A missing backend in a legacy run is reported as `int8:unverified`. If the reference variant is affected, all speed-ups are suppressed.

## Real-GPU Acceptance Gates

A `--fast-fp8` variant (`fp8_plain_on` or `fp8_scaled_on` on SM 8.9+ GPUs such as L4) passes only if **all** of the following hold:

1. **Speed:** Median per-step DiT latency (`DiT step (ms)`) beats `bf16_ref` with inter-round `Spread` under `2%`.
2. **No silent fallbacks:** `rowwise_fallback_count == 0` on supported shapes and `fp8_mode == "native_fp8"`.
3. **Memory:** `peak_mb` does not exceed `bf16_ref`.
4. **Image equivalence:** `tools/perf/score_images.py same` against `bf16_ref` achieves median **PSNR >= 25 dB** and median **LPIPS <= 0.08** (matching or approaching `int8_convrot` quality).
