# Detail Daemon

Built-in Forge Neo Remi extension (expand **Detail Daemon** in txt2img or img2img; default off) for adjusting image detail or smoothness during sampling without LoRAs or ControlNets. Works across SD 1.5, SDXL, Flux, Qwen-Image, and Anima, with support for multiple daemons and Hires. fix passes.

## How It Works

Detail Daemon scales the sampler's sigma (noise level) schedule over normalized sampling progress `(0, 1)`:

- **Positive amount** lowers sigma so the model denoises slightly less at those steps, leaving residual noise that later steps turn into finer detail.
- **Negative amount** raises sigma to smooth out fine detail.
- Keep early steps (composition/color) and final steps (cleanup) unadjusted so mid-to-late steps shape detail without breaking structure.
- **Anima**: a lower sigma alone made Anima read the image as faded. On Anima 2B a positive amount washed the image out and took detail away, and a negative one burnt it in. On Anima-3.8B a negative amount burnt the image in and a positive one faded it. On Anima the daemon also scales the model's input to the lowered sigma's signal level, so a positive amount adds detail and a negative one smooths, at the image's own tone, as on SD. Other models keep the lowered sigma alone: measured at `±0.1`, Lumina 2, Flux and Z-Image already get more detail from a positive amount and less from a negative one, and Qwen-Image changes little (its tone fades slightly at `+`); scaling their input made the daemon do next to nothing on Lumina 2, Z-Image and Qwen-Image and turned it slightly the wrong way on Flux. It is the model, not the prompt or the schedule: Lumina 2 with Anima's prompt and CFG still gets more detail at `+`, and Anima with a photo prompt still loses it, both at Shift 3. Why Anima reads a lowered sigma this way is not known.

## Controls & Modes

- **Amount / Start / End / Bias / Exponent / Fade / Smooth**: shape the adjustment curve over the normalized step range (`Amount`, `Start Offset`, and `End Offset` are unbounded number inputs).
- **Live schedule preview**: the `sigma-curve` widget (`webui/src/widgets/sigma-curve`) mirrors `make_schedule` client-side with per-daemon thumbnails (cross-checked against `schedule.fixture.json` in Python and frontend tests).
- **Modes (`both`, `cond`, `uncond`)**: `cond` and `uncond` edit only their respective latent branch for subtler changes; `both` affects both branches and tends to introduce stronger detail/artifacts.

## Caveats

- Does not properly support `AND` composable prompts when `batch_size > 1` or with negative prompt weights in `cond`/`uncond` modes.
- Harder to tune on few-step distilled models (Turbo, Lightning).
- Distinct from AlignYourSteps and FreeU; conceptually similar to [ReSharpen](https://github.com/Haoming02/sd-webui-resharpen) via a different sigma-scheduling mechanism.

## Credits

Originally by [muerrilla/sd-webui-detail-daemon](https://github.com/muerrilla/sd-webui-detail-daemon).
