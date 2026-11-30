# Dynamic Shift Scheduler

Built-in Forge Neo Remi extension (open **Dynamic Shift** below the sampler controls in txt2img or img2img; default off) that ramps the flow-matching **shift** across sampling steps instead of applying a single constant value. Supports flow-matching models: those with `use_shift = True` (Anima, Lumina, Z-Image, etc.) and those on the `PredictionFlux` predictor (Qwen-Image, FLUX), whose `mu` shift is read as `s = exp(mu)`; skips SDXL/SD1.5 with a console notice.

## Why & How It Works

A high shift concentrates steps in high noise (stronger composition/anatomy); a low shift concentrates steps in low noise (finer detail). Because Forge Neo's `PredictionDiscreteFlow.timestep(sigma)` is `sigma × 1000`, shift only affects step spacing. Dynamic Shift evaluates `sigma(t) = s·t / (1 + (s − 1)·t)` with a per-step interpolated `s`, enforces strict monotonicity, appends `0.0`, and supplies the schedule via `p.sampler_noise_scheduler_override(steps)` without monkeypatching. A constant ramp (`start == end`) reproduces the stock `FlowMatchEulerDiscrete` schedule.

## Usage & Controls

- **Shift @ first step / Shift @ last step**: endpoints of the ramp, plotted live against both constant-shift references over the current step count.
- **Curves**: `Linear`, `Cosine` (default, smooth ease-in/out), `Exponential` (stays closer to the start value longer).
- **Hires. fix modes**: *Same as first pass*, *Custom* (separate hires ramp), or *Static (built-in shift)*.
- **XYZ Plot axes**: `[DynShift] Start`, `[DynShift] End`, `[DynShift] Curve` (using any axis auto-enables the extension for that cell).
- **Infotext**: active ramp settings are written to PNG metadata and restored on paste / *Send to*.

### Anima starting points (30–50 steps, CFG 4–5)

| Ramp | Curve | Effect |
|---|---|---|
| `5.0 → 1.5` | Cosine | Composition-first general default |
| `3.0 → 1.0` | Linear | Subtle sharpening over stock shift 3 |
| `2.0 → 6.0` | Linear / Cosine | Reversed ramp for low-denoise img2img |

## Limitations

- Overrides **Schedule type** and built-in **Shift** on K-diffusion samplers (Euler, DPM++, etc.); enabling Dynamic Shift resets Schedule type to `Automatic`. Timestep/alternate samplers do not consume `sampler_noise_scheduler_override`. Prompt-editing fractions (`[a:b:0.5]`) still read the built-in shift.
- `Anima Flow Euler`, `Anima Flow UniPC2`, `Anima Flow PC3`, and `Anima SPEED` lock the official `Anima FlowMatch` schedule: selecting one disables Dynamic Shift in the GUI and skips it in API/CLI runs (recorded in infotext).
- Defers to any scheduler override already installed by an earlier script.
