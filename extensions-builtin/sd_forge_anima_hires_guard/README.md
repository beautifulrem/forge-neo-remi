# Anima Hires Guard

Built-in, default-off Anima-only resolution guard for base passes and Hires. fix targets (runs after the bundled Anima resolution randomizer; inert on non-Anima models).

## Controls

- **Policy**: report-only or safe-clamp.
- **Presets & limits**: Low VRAM, Balanced, Detail, or custom limits for base/Hires megapixel ceilings, maximum per-axis upscale ratio, and optional 16-pixel alignment.

## Behavior

- **Grid alignment**: aligns Hires targets to `lcm(Resolution Step, 16)` when 16 px alignment is enabled (or `Resolution Step`, default 64 px, when off), matching Anima's 8× VAE + 2× patch embedding so Forge's post-guard rounding leaves the checked size unchanged.
- **Ceiling-aware clamping**: rounds downward if nearest-grid snapping would exceed an MP or per-axis limit, and falls back to the safe base size (snapped to the Hires grid) rather than shrinking below the base on either axis. Active clamping writes explicit Hires width/height.
- **Upscale button & infotext**: txt2img's Upscale button preserves the finished base size and guards only the Hires target. Selected limits, applied adjustments, and replaced requests (`Hires upscale` / `Anima Hires requested resize`) save to PNG metadata and round-trip identically on paste.
