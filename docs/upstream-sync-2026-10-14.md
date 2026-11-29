# Upstream Sync — 2026-10-14

Git merge of Forge Neo `neo` at [`46af880c`](https://github.com/Haoming02/sd-webui-forge-classic/commit/46af880c003d31846bbea984ce00fc7be247ce5b) (previous baseline `710f1e25`). Unlike the [2026-10-02 selective port](upstream-sync-2026-10-02.md), this aligns Git history so `git log remi..upstream/neo` is empty; the four earlier adapted commits (`3a3dea7`, `ad88b6b`, `21886f4`, `ceff516`) keep their Remi adaptations.

## Integrated as Upstream

| Upstream commits | Change |
| --- | --- |
| `83391b9` Qwen-Image-2.1 | New model family: engine, DiT, VAE, Qwen3-VL 8B encoder, fused `img_mlp.gate_up` LoRA keys. |
| `bd1d015` Anima ControlLLLite | Shared `backend.nn.anima.BLOCK_MAPPINGS` for LoRA loader and 28->40/52 ControlLLLite remapping. |
| `8e07391`, `a607f87`, `97b26fb` | **Batch Cond/Uncond** setting (splits cond/uncond when off); NeverOOM UNet offload; `k_model` memory estimate. |
| `558e26c`, `7aa43a9`, `ede60e1`, `58700b9` | SDPA small-query fast path + gfx1151 contiguous-KV fix; MPS `INT_MAX` VAE attention slicing; causal flash attention; VAE channel fix. |
| `c3b4291`, `46af880`, `ce6848b`, `aa144fa`, `af59a35` | API progress skips forced preview; API script defaults via `api_info`; subfolder VAE/TE dropdowns; `main_entry.on_refresh_checkpoint` callbacks. |
| `831d242`, `dde0f32`, `d70373e`, misc | **Extras -> DeGrid** post-processing; header-only corrupt-model errors; `comfy-kitchen` 0.2.37; non-Anima/quantization/UI cleanups. |

## Adapted for Remi

| File | Resolution |
| --- | --- |
| `backend/diffusion_engine/anima.py` (`4636587`) | Kept `text_processing_engine_anima` with read/write alias `text_processing_engine_qwen` for NegPiP, FreeFuse, and [forge-anima-3.8B](https://github.com/GumGum10/forge-anima-3.8B) (closes 2026-10-02 follow-up). |
| `backend/text_processing/_comfy.py`, `anima_engine.py` | Took upstream `_comfy.py` for non-Anima engines while keeping `memory_management.text_encoder_device()` in `SDClipModel.forward`; kept 2026-10-02 `anima_engine.py`. |
| `extensions-builtin/sd_forge_spectrum/` (`90c2766`) | Kept Remi's per-branch forecaster (already rebuilds on shape changes and split cond/uncond calls). |
| `backend/operations_mixed_precision.py`, `main_entry.py`, `README*.md`, `tests/test_anima_lora_*.py` | Deduplicated `_GROUPED_INT8_FORMATS`/imports; kept Remi READMEs with Qwen-Image-2.1 and ControlLLLite additions; verified `ANIMA_BLOCK_MAPPINGS` against `BLOCK_MAPPINGS`. |

## Validation

Unit tests recorded in the merge commit passed; GPU checks for ControlLLLite remapping, Qwen-Image-2.1, and `batch_cond_uncond=False` with Anima extensions remained pending.
