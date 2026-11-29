# Anima FreeFuse

Built-in Anima port of [FreeFuse](https://github.com/yaoliliu/FreeFuse) (pinned to commit `7a76c3ac43ef3c27c7a3f8126e29e6021d837c80`) for spatially isolated multi-subject LoRA generation in txt2img and img2img. Enabling the panel selects `Anima FreeFuse Euler` and switches prompt LoRAs to online mode for the run (restoring the previous setting afterward).

## Two-Pass Pipeline

1. **Collection pass**: `Anima FreeFuse Euler` runs from the initial noise through the configured collection step with the selected subject LoRAs bypassed.
2. **Mask extraction**: collects concept attention from the configured cross-attention block and turns CrossAttn + unit-RMS SelfConcept top-k maps into balanced, cleaned per-image masks (unit RMS avoids adaLN activation-scale collapse). Batch items receive independent masks repeated only across their own CFG branches.
3. **Routed generation pass**: resets stateful guidance and restarts from the exact same initial noise, masking each subject LoRA's spatial additive output and applying optional cross-attention bias to boost matching concept tokens and suppress mismatched ones.

**Block layout**: collect block and attention-bias blocks use 2B (28-block) indices. On 2.9B (40-block) and 3.8B (52-block) models, the collect block maps to its original block, while attention-bias ranges include inserted copies (`0-27` covers every block; legacy `0-51` still works).

## Requirements & Safeguards

- Requires an Anima checkpoint, 2–3 active subject LoRAs (GUI selectors must match loaded filename/stem), standard additive unit `strength_model` LoRA patches, and `S-churn = 0` for identical pass-1/pass-2 trajectories.
- Every trigger phrase must appear verbatim in every positive prompt in the batch.
- **`AND` prompts unsupported**: rejected with an abort and console error (`Anima FreeFuse does not support AND prompts`). Prompt editing (`[a:b:N]`, `[a|b]`) is supported per step, but edits that shift concept or background token positions (including token-count changes when no background phrase is set) are rejected.
- **Feature conflicts & composition**: mutually exclusive with Regional Conditioning and Artist Mixer (GUI disables them; API/CLI gives FreeFuse priority, clears refiner switching, and records overrides in infotext). Forces Spectrum to actual evaluations; composes with Modulation Guidance, LoRA Layer Weight, LoRA Stage Scheduler, Cross-Attention Boost, and NegPiP.
- **Mask scope**: only image-sequence DiT LoRA outputs are spatially masked in phase 2; non-spatial DiT paths (cross-attention K/V, timestep projections) are bypassed in phase 1 and unmasked in phase 2, while text-encoder adapters stay active throughout.

## License & Credits

Mask utilities ported from [yaoliliu/FreeFuse](https://github.com/yaoliliu/FreeFuse) (Apache-2.0); see `LICENSE-APACHE-2.0` and `NOTICE`.
