# Detail Daemon

Built-in Forge Neo Remi extension (expand **Detail Daemon** in txt2img or img2img; default off) for adjusting image detail or smoothness during sampling without LoRAs or ControlNets. Works across SD 1.5, SDXL, Flux, Qwen-Image, and Anima, with support for multiple daemons and Hires. fix passes.

## How It Works

Detail Daemon scales the sampler's sigma (noise level) schedule over normalized sampling progress `(0, 1)`:

- **Positive amount** lowers sigma so the model denoises slightly less at those steps, leaving residual noise that later steps turn into finer detail.
- **Negative amount** raises sigma to smooth out fine detail.
- Keep early steps (composition/color) and final steps (cleanup) unadjusted so mid-to-late steps shape detail without breaking structure.

## Controls & Modes

- **Amount / Start / End / Bias / Exponent / Fade / Smooth**: shape the adjustment curve over the normalized step range (`Amount`, `Start Offset`, and `End Offset` are unbounded number inputs).
- **Live schedule preview**: the `sigma-curve` widget (`webui/src/widgets/sigma-curve`) mirrors `make_schedule` client-side with per-daemon thumbnails (cross-checked against `schedule.fixture.json` in Python and frontend tests).
- **Modes (`both`, `cond`, `uncond`)**: `cond` and `uncond` edit only their respective latent branch for subtler changes; `both` affects both branches and tends to introduce stronger detail/artifacts. (On Forge backends, `cond` and `uncond` modes are unsupported; only `both` applies.)

## Caveats

- Does not properly support `AND` composable prompts when `batch_size > 1` or with negative prompt weights in `cond`/`uncond` modes.
- Harder to tune on few-step distilled models (Turbo, Lightning).
- Distinct from AlignYourSteps and FreeU; conceptually similar to [ReSharpen](https://github.com/Haoming02/sd-webui-resharpen) via a different sigma-scheduling mechanism.

## Credits

Originally by [muerrilla/sd-webui-detail-daemon](https://github.com/muerrilla/sd-webui-detail-daemon).
