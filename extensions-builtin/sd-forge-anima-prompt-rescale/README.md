# Anima Prompt-Schedule Rescaler

Built-in Forge Neo Remi extension (expand **Anima Prompt-Schedule Rescaler** in txt2img or img2img; default off) that rescales [prompt-editing schedules](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#prompt-editing) (`[from:to:when]`, `[to:when]`, `[from::when]`) when moving a prompt from txt2img to img2img.

## Why & How It Works

In Forge, img2img builds conditioning schedules against the full **Steps** slider (`p.steps`) while only running `t_enc = int(min(denoise, 0.999) × target_steps)` steps with a 0-based step counter. A schedule like `[@guweiz:@wlop:15]` authored for 35-step txt2img (~43% in) therefore fires at step 15 of 17 (~88%) in 35-step / 0.5-denoise img2img, or never fires if `when > t_enc`.

The rescaler re-targets every `when` (including nested schedules) to the same fraction of the executed pass:

```text
f        = when / source_steps                     # or `when` directly if fractional
t_enc    = int(min(denoise, 0.999) × target_steps) # or target_steps when img2img fix steps is enabled
when_new = round(f × t_enc)                        # e.g. [@guweiz:@wlop:15] (35 -> 35@0.5) => 7
```

Alternation (`[a|b|c]`), attention weights (`(detail:1.3)`), and plain text are untouched.

## Usage

- **Manual tool (txt2img & img2img)**: paste a prompt, set **Source steps**, **Target steps**, and **Denoise**, then click **Rescale schedule** (runs server-side). **Use as prompt** copies the result to the prompt box; **Output as fractions** formats `when` as decimals.
- **Auto-apply (img2img only)**: enable **Auto-rescale this img2img generation's schedules** and set **Source steps**. Both positive and negative prompts are rescaled on generate using live Steps and Denoising strength, and infotext records `Anima schedule rescale: src35->tgt35@d0.5`.
- **Infotext round-trip**: PNG info stores the rewritten prompt and leaves auto-apply off, so pasting reproduces the image without rescaling twice (`tests/test_remi_extensions_e2e.py`, case `prompt_rescaler`). Parsing errors fall back safely to the original prompt.

## Notes

- Forge's **img2img fix steps** setting is detected automatically (targeting full `target_steps`).
- Multi-call solvers (PC3, UniPC, Heun, AB2) increment Forge's step counter per model call, so exact firing points can drift slightly from nominal steps.
- Loads after **Prompt Anchor**, so schedules inside the anchor prompt are also rescaled during img2img auto-apply.
- Works with any sampler, not only Anima samplers.
