# Anima Cross-Attention Boost

Built-in, default-off Anima port of `--xattn_boost` from [sorryhyun/anima_lora](https://github.com/sorryhyun/anima_lora) (MIT, commit `703b34b4`). While sigma is at or above the band threshold, multiplies every block's cross-attention residual on positive-prompt rows by `Strength` and applies mean token-norm matching to strengthen early high-noise text adherence with zero extra model forwards.

## Controls

| Control | Default | Notes |
|---|---|---|
| Strength | `2.0` | Cross-attention residual gain (`1.0` = off; `1.5` weaker, `2.5–3` untested upstream). |
| Band (sigma) | `0.85` | Minimum absolute sigma to boost (`0.85` ≈ first 10 of 28 steps at shift 3; exact step count depends on scheduler/shift). |
| Norm matching | `0.5` | Mean-norm correction exponent (`1.0` restores unboosted mean norm; `0.0` raw gain, +18–25% saturation upstream). |

## Behavior & Trade-offs

- **Scope**: boosts positive CFG rows (and all rows at CFG 1) across all blocks on 2B, 2.9B, and 3.8B models (including edit-model reference frames); negative rows are untouched. Hires. fix, img2img, and PC3 endpoint probes are gated by their own absolute sigma.
- **Composition**: wraps each block's active cross-attention forward per call and always restores on exit/error, composing with Regional Conditioning, FreeFuse, Artist Mixer, NegPiP, NAG, and Anima SPEED (norm matching applies to block output because the following MLP LayerNorm is scale-invariant). Spectrum runs actual forwards and per-block `torch.compile` runs eager inside the band.
- **Upstream trade-offs** (qualitative 2B findings, not benchmarked in Remi): improves multi-subject binding and scene adherence for known concepts, but amplifies every tag equally (framing, counts, and small details may drift; artist/style tags dilute content gain).

## License & Credits

Re-implemented from [sorryhyun/anima_lora](https://github.com/sorryhyun/anima_lora) (MIT); see `NOTICE`.
