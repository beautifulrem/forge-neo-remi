# Forge Neo Remi — Inference, Memory & Cross-Platform Performance

> Baseline date: 2026-11-22 · Revision: `remi` @ `8b1b749e81de` (+ MPS memory & mixed-precision optimizations) · Companion UI report: [ui-performance.md](ui-performance.md) · Harness: [`tools/perf/bench_inference.py`](../../tools/perf/bench_inference.py) (JSON schema v1, Gradio-free)

## 1. Benchmark Methodology & Commands

Cross-system comparisons (**Remi vs. Forge Neo vs. ComfyUI**) hold hardware/OS/PyTorch, checkpoint hashes, precision (`BF16`/`FP8`/`INT8-ConvRot`/`GGUF`/`SVDQuant`/`NVFP4`), sampling params, and seeds (`12345` single-image; `12345..12364` 20-seed ablations) constant, alternate `A, B, B, A` after synchronized warm-ups, and record median/p95 step latency, `it/s`, cold/warm/switch times, peak CUDA/MPS/RSS memory, 100-job queue soak RSS slope & FD deltas, and `rel_l2_error`/`MAE`/`PSNR`/`SSIM`/`LPIPS`.

```sh
# CPU-synthetic CI baseline & Apple Silicon MPS micro-benchmarks (all suites + 100-job soak)
venv/bin/python tools/perf/bench_inference.py --synthetic --device cpu --linear-dim 2048 --tokens 512 --steps 16 --warmup-steps 3 --soak-jobs 100 --suites inference,model_lifecycle,quantization,optimizations,soak,parity_diagnosis --out bench_cpu.json
venv/bin/python tools/perf/bench_inference.py --synthetic --device mps --linear-dim 2048 --tokens 1024 --steps 20 --warmup-steps 3 --soak-jobs 100 --suites inference,model_lifecycle,quantization,optimizations,soak,parity_diagnosis --out bench_mps.json
# Real-checkpoint runs (target: remi | forge-neo | comfyui), comparison Markdown, & parity diagnosis
venv/bin/python tools/perf/bench_inference.py --real --target remi --system remi --base-url http://127.0.0.1:7860 --checkpoint anima-turbo-v1.1.safetensors --second-checkpoint anima-base.safetensors --width 768 --height 768 --steps 8 --cfg-scale 1.0 --sampler Euler --scheduler Simple --runs 5 --out remi.json
venv/bin/python tools/perf/bench_inference.py --compare remi.json forge_neo.json comfyui.json --markdown-out comparison.md
venv/bin/python tools/perf/bench_inference.py --diagnose-parity
```

Real-checkpoint cross-system matrix targets **Anima Turbo 2B** (768², 8 steps, CFG 1), **Qwen-Image-2.1 Turbo** (1024², 8 steps, RGBA), and **FLUX.3 Image Klein** (1024², 16 steps) on CUDA (8–24 GB) and MPS (16–64 GB), plus 20-seed quantization/attention/accelerator ablations (`per-block compile`, `Spectrum SEA`, `Prefix KV Cache`).

## 2. Apple Silicon MPS Optimizations Landed

Six hot-path issues in `backend/memory_management.py` and `backend/operations_mixed_precision.py` were fixed and verified in `tests/test_remi_mps_perf.py`:

1. **Metal budget & `empty_cache()` storms**: `get_total_memory("mps")` over-reported 100% of host RAM and `get_free_memory()` always satisfied `> 0.25`, flushing Metal on every `load_models_gpu()`. Added `mps_memory_info()` capped at `recommended_max_memory()` and gated `soft_empty_cache(force=False)` on reclaimable bytes.
2. **`mps` vs `mps:0` device identity**: `torch.device("mps") == torch.device("mps:0")` is `False`, breaking `cast_to()` no-ops and resident memory checks. Added `_same_device()` and `_canonical_device()`.
3. **Per-step quantized weight dequantization**: Added headroom-bounded LRU `_MPSDequantCache` (capped at `min(25% surplus headroom, 2 GiB)`, override via `REMI_MPS_DEQUANT_CACHE_MB`), active for resident MPS weights without LoRA `weight_function`, auto-invalidated on weight mutation/`soft_empty_cache()`/GC and purged before eviction.
4. **Synchronous `.item()` stall & FP16 copy**: Precomputed `_scale_is_unit` on CPU in `Embedding._load_from_state_dict()`, made ConvRot FP16 scaling in-place (`w.mul_(scale)`), and gated `QUANT_ALGOS.get(...)` behind `_use_quantized`.
5. **MPS SDPA opportunity**: MPS defaults to `attention_basic()`; enabling `--use-pytorch-cross-attention` (`attention_pytorch` SDPA) is **2.34× faster** with lower FP32 error (kept opt-in pending real-checkpoint parity sign-off).
6. **CPU-only CI safety**: Clean `CPUState.CPU` fallback and `mac_version() is None` guard in `should_use_bf16()`.

## 3. Measured Host Results

**Host**: Apple Silicon `arm64` (10 cores, 16,384 MB RAM, **12,124.2 MB** Metal budget, `macOS-27.2.1-arm64`, Python 3.13.15 Gradio-free, PyTorch 2.15.0, `comfy-kitchen 0.2.41`).

### MPS Synthetic Inference, Lifecycle & Quantized Linear (`1024 × 2048 → 2048`, BF16)

- **4-block Synthetic DiT (1024 tokens, dim 256, 20 steps)**: **4.504 ms** median / 5.670 ms p95, **222.02 it/s**, first/steady image `0.0987 s` / `0.0899 s`, peak MPS alloc/driver/RSS `7.63 / 48.47 / 362.06 MB`. Lifecycle (6.13 MB safetensors): cold `0.0220 s`, warm `0.0141 s`, A↔B switch `0.0340 s`, unload `0.0172 s` (**0.00 MB** post-unload).

| Format | Storage (MB) | Compression | Cached MPS (ms) | Uncached MPS (ms) | Cache Speedup | Hit Rate | Rel L2 Error | PSNR (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` (ref) | 8.000 | 1.00× | 3.213 | — | — | — | 0.00000 | 99.99 |
| `fp8_e4m3` | 4.000 | 2.00× | **2.895** | 3.099 | **1.07×** | 95.7% | 0.02657 | 51.26 |
| `fp8_rowwise` | 4.008 | 2.00× | **2.825** | 3.838 | **1.36×** | 95.7% | 0.02640 | 51.32 |
| `int8_convrot` | 4.008 | 2.00× | **2.746** | 4.111 | **1.50×** | 95.7% | 0.00873 | 60.93 |
| `nvfp4` | 2.250 | 3.56× | **2.889** | 4.883 | **1.69×** | 95.7% | 0.09414 | 40.27 |
| `gguf_q8_0` | 4.250 | 1.88× | 3.613 | — | *(GGUF)* | — | 0.00666 | 63.28 |
| `svdquant_w4a4` | 2.008 | 3.98× | 7.870 | — | *(eager)* | — | 0.14977 | 36.24 |

### Attention, Accelerators, 100-Job Soak & CPU Baseline

| Suite / Variant | Measured (MPS) | Speedup / Delta | Notes |
| --- | --- | --- | --- |
| Attention: `basic` vs `sdpa` (1024 tok, 8×64) | `2.111 ms` vs **`0.902 ms`** (p95 `2.323` vs `1.083`) | **2.34×** | Max abs diff vs FP32 `4.9e-5` -> `3.4e-5` (PSNR `68.07 dB`); `sage`/`flash`/`xformers` CUDA-only. |
| Accelerator: `eager` vs `spectrum_forecast` (20 steps) | `21.68 ms` vs **`15.13 ms`** (12 real + 8 forecast) | **1.43×** | Max abs diff `0.00391` (`80.58 dB`); `per_block_compile` CUDA Inductor target. |
| 100-job SQLite WAL Soak (MPS / CPU) | `0.123 s` / `0.062 s`, 9 model switches | RSS slope **0.06 / 0.72 MB/100 jobs** | Device mem `0.63 -> 0.63 MB`, FD Δ **0**, leak detected: **NO**. |
| CPU-synthetic CI baseline (`512×2048`, 16 steps) | `180.70 it/s` (`5.534 ms` med), RSS `233.6 MB` | `sdpa` **2.16×**, `spectrum` **1.36×** | Cold `0.013 s`, warm `0.005 s`, switch `0.023 s`; `int8_convrot` `3.408 ms` (61.06 dB). |

## 4. Static Diagnosis: Historical `smoke_real.py` Pixel-Parity Drift

In [upstream-sync-2026-11-22.md](../upstream-sync-2026-11-22.md), `tools/smoke_real.py` drifted from the 2026-10-27 baseline ([smoke/2026-10-27.json](smoke/2026-10-27.json), `mean 0, max 0`) by **`mean 8.3677, max 247`** on both `/sdapi/v1` and `/api/v2/jobs` while staying bitwise deterministic run-to-run (`max diff 0`). Static inspection (`--diagnose-parity`) identifies two upstream commits merged in `27cbc152` (2026-11-18):

1. **Primary (`b59500ed`, `backend/attention.py:get_attn_precision`)**: Restored a missing `return` statement. Previously `get_attn_precision()` returned `None`; fixing it activated macOS ≥ 14.5 `float16 -> float32` attention upcasting across Qwen3-0.6B and all 28 Anima DiT blocks under MPS `attention_basic()`, deterministically shifting 8-step Euler pixels.
2. **Secondary (`865255e6`, `backend/nn/_wan_cache.py` + `wan_vae.py`)**: Enabled striped Conv3d (`strip_apply`) when `x.numel() > 2^24` (768² 96-ch tensor has 56.6M elements), altering FP reduction order by ~1–2 LSB.
3. **Closure**: `b59500ed` is an intentional upstream accuracy fix; confirm once on Apple Silicon with `anima-turbo-v1.1.safetensors`, regenerate `anima_turbo_txt2img_seed12345.png` under the FP32-upcast baseline, and record `PSNR`/`SSIM` alongside bitwise parity.
