# Anima Guidance & Corrections

Built-in Forge Neo Remi controls (txt2img and img2img) for inference-time Anima guidance, sampler corrections, and CLIP modulation. Inert on non-Anima models; patches a cloned model per pass, wraps existing CFG hooks where composable, multiplies guidance by `AND` weight sums, skips negative passes at CFG 1 when returning conditional predictions, and records active mode + disabled-switch `False` markers in infotext for exact paste restoration.

## CFG Combine Modes

Non-Standard modes replace any existing CFG hook (recorded in metadata) and disable Momentum Guidance; Skimmed CFG, CFG active range, and DCW (except with FDG) compose.

| Mode | Space | Key defaults & behavior |
|---|---|---|
| **SMC-CFG** | Velocity | Adaptive sliding-mode controller (`alpha=0.2`, `lambda=5.0`, per-image `alpha * mean\|e\|`); skipped at CFG 1. |
| **CFG-Zero\*** ([arXiv:2503.18886](https://arxiv.org/abs/2503.18886)) | Residual (`x - denoised`) | Projects `v_cond` onto `v_uncond` (`s*`). `Zero-init steps` (default `1`) skips the first N distinct-sigma forwards on full-schedule passes only (not Hires/img2img; PC3 probes excluded; Spectrum forced actual). |
| **APG** ([arXiv:2410.02416](https://arxiv.org/abs/2410.02416)) | Denoised (`x0`) | Paper Algorithm 1 (`cond + (w - 1) * (orth + eta * par)`) with per-image norm cap and reverse momentum (`eta=0`, `norm=0`, `momentum=-0.5`); resets after FreeFuse probes, skips PC3 probes. |
| **TCFG** ([arXiv:2503.18137](https://arxiv.org/abs/2503.18137)) | Residual (`x - denoised`) | Closed-form 2×2 Gram top eigenvector (`float32`) filtering tangential uncond components; no extra settings or forwards. |
| **FDG** *(experimental)* | Denoised (`x0`) | Splits `cond - uncond` via 2-level Laplacian pyramid: low band uses CFG, high band uses `FDG detail guidance` (default `12.0`). Disabled with DCW, Momentum, and `Anima ER SDE CNS`. |

## Composable Guidance & Corrections

- **Skimmed CFG**: anti-burn transform applied to cond/uncond before the CFG combine (`Skimming fallback CFG`, `Full skim negative`, `Disable flipping filter`, model-time start/end/flip via `percent_to_sigma`).
- **NAG**: cross-attention extrapolation away from the negative prompt (`scale=2.0`, `tau=2.5`, `alpha=0.5`, model-time window `0.0–0.5`, works at CFG 1 by projecting negative K/V with NegPiP V-only negation). Reports inactive outside its window so `torch.compile` stays compiled; skips Regional/Artist Mixer synthetic branches.
- **Momentum Guidance**: adds `strength * (v - EMA)` to post-CFG velocity (`strength=0.5`, `decay=0.6`), zero extra forwards; requires Standard CFG and single-eval Euler samplers (`Euler`, `Anima Flow Euler`, `Anima FreeFuse Euler`).
- **CFG Active Range**: restricts the CFG combine to `[start, end]` in model denoising time (`percent_to_sigma`, default `0.0–1.0`); skips negative forwards outside the range when unused by other hooks.
- **DCW**: post-step SNR-t latent bias correction (`lambda=-0.015`, `one_minus_sigma`, Haar `LL`) applied on sigma advance via pre-denoiser callback. Single-eval samplers only (no Heun/DPM2/UniPC/DDIM, no inpaint mask, incompatible with FDG; conflicts logged in `Anima conflict resolution`).

## Samplers & Flow Controls

- **Anima ER SDE CNS**: keeps Forge's ER-SDE math and recolors stochastic noise using an Anima-calibrated gamma matrix (6 KiB HTTPS download, ≤1 MiB limit, hard-coded SHA-256 verified, fetched once per job before sampling; retries after 10 min on failure, falling back to white noise). Has no effect on ODE Flow samplers.
- **Flow corrective controls**: exposes `Anima Flow UniPC2` (`bh1`/`bh2`, early-corrector suppression, per-sample dynamic thresholding) and `Anima Flow PC3` (max gamma, error tolerance); metadata writes controls only for the active sampler.

## CLIP Modulation Guidance

Adds optional global CLIP-L conditioning (`proj(base) + w * (proj(dir+) - proj(dir-))` on cond rows, `proj(neg)` on uncond rows) scaled per block into AdaLN-LoRA inputs while leaving the final layer unmodified.

- **Depth mapping**: the 28-block 2B adapter maps to preserved original blocks on 2.9B (40-block) and 3.8B (52-block) models (`Start`/`End` count adapter blocks; unsupported depths rejected before download).
- **Text & execution**: CLIP encodes plain first-step text (dropping emphasis syntax, replacing `BREAK` with space); the adapter projection runs once on CPU per pass. Spectrum explicitly wraps the modulation wrapper per pass.
- **Weights & security**: Automatic mode downloads revision-pinned, SHA-256-verified weights on enable (`weights_only=True` for `.pt`, bundled FLUX CLIP-L config/tokenizer). `Local file` mode only permits files inside `models/` (rejects UNC/`//` paths and escaping symlinks) and is disabled under `--hide-ui-dir-config`.

## License & Credits

Distributed under AGPL-3.0 with third-party attributions in `NOTICE` and `LICENSE-APACHE-2.0`: [Extraltodeus/Skimmed_CFG](https://github.com/Extraltodeus/Skimmed_CFG) (Apache-2.0), [sorryhyun/ComfyUI-Spectrum-KSampler](https://github.com/sorryhyun/ComfyUI-Spectrum-KSampler) (MIT), Hugging Face `diffusers` APG (Apache-2.0), `pamparamm/sd-perturbed-attention`, and `quickjkee/modulation-guidance` (MIT).
