# Anima DAVE Diversity

Built-in, default-off Anima port of **DAVE** (DC Attenuation for diVersity Enhancement, ICML 2026, [arXiv:2606.06813](https://arxiv.org/abs/2606.06813)). To break cross-seed layout collapse caused by early spatial-mean (DC) convergence in DiT block features, DAVE applies `h ← h − strength · mean(h)` to selected block outputs during the first `tau` of the schedule with zero extra model forwards.

## Controls

| Control | Default | Notes |
|---|---|---|
| Strength | `0.30` | Fraction of spatial DC removed per block; layout diversity often peaks around `0.05–0.2`. |
| Tau | `0.10` | Leading fraction of the full schedule; keep `≤ 0.10` to avoid garbling hands and text. |
| Blocks | `8-18` | 28-block (2B) indices; on 2.9B/3.8B each maps to its original block only (keeping 11 edited blocks). |

## Behavior

- Computes the mean per sample and per channel over generated-image tokens only (edit-model reference frames are untouched); edits both conditional and unconditional CFG rows.
- Window is measured on the full schedule, so Hires. fix and img2img passes only activate if their denoising strength reaches `tau`. PC3 endpoint probes are gated by their own sigma.
- Block forwards are patched only during windowed calls and always restored on exit/error. Spectrum forces actual forwards and per-block `torch.compile` runs eager inside the window; composes with Anima SPEED, Regional Conditioning, FreeFuse, and Artist Mixer.

## License & Credits

Ported from [sorryhyun/ComfyUI-Anima-DAVE](https://github.com/sorryhyun/ComfyUI-Anima-DAVE) (MIT, commit `83143e8d`); see `NOTICE`.
