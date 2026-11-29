# Anima Regional Conditioning

Built-in Forge Neo Remi spatial prompt router for Anima (txt2img and img2img). Encodes up to three regional prompts independently, evaluates them in selected cross-attention blocks, and blends them via normalized `0..1` rectangular token masks recomputed for each base and Hires. fix latent size.

## Controls & Layout Editor

- **Per-region controls**: prompt (supports `[a:b:N]` and `[a|b]` prompt editing per step), active toggle, normalized `X / Y / Width / Height`, strength, plus global feather, base preservation, block range, and model-time sampling window (`Start`/`End` via `percent_to_sigma`, not step count).
- **Block mapping**: 2B (28-block) indices; on 2.9B/3.8B each index also selects its inserted copies so ranges cover the same depth.
- **Interactive box editor** (`webui/src/widgets/region-boxes`): drag regions to move/resize with center/neighbor snapping (`Shift` disables snap), nudge with arrow keys (`Shift` resizes, `Alt` moves 10 steps), or tile into 2–3 columns/rows. Reads and writes the underlying sliders directly (`region_editor` trailing arg is unused and optional in API calls).

## Behavior

- Modifies conditional CFG rows only; unconditional rows keep the normal negative prompt.
- Overlapping regions are weight-normalized (order-independent); strength caps at full replacement minus Base preserve (values `> 1` sharpen feathered edges and increase overlap priority).
- Feathering softens interior edges symmetrically across shared seams while leaving canvas-border edges un-faded.
- Forces Spectrum to actual model evaluations while active; installs temporary hooks with no persistent monkeypatching.

## License & Credits

Adapted from [Sen-sou/Comfyui-Anima-Regional-Conditioning](https://github.com/Sen-sou/Comfyui-Anima-Regional-Conditioning) (MIT); see `NOTICE`.
