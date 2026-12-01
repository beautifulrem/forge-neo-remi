# Detail Daemon

Built-in Forge Neo Remi extension (expand **Detail Daemon** in txt2img or img2img; default off) for adjusting image detail or smoothness during sampling without LoRAs or ControlNets. Works across SD 1.5, SDXL, Flux, Qwen-Image, and Anima, with support for multiple daemons and Hires. fix passes.

## How It Works

Detail Daemon scales the sampler's sigma (noise level) schedule over normalized sampling progress `(0, 1)`:

- **Positive amount** lowers sigma so the model denoises slightly less at those steps, leaving residual noise that later steps turn into finer detail.
- **Negative amount** raises sigma to smooth out fine detail.
- Keep early steps (composition/color) and final steps (cleanup) unadjusted so mid-to-late steps shape detail without breaking structure.
- **Flow models (Anima, Lumina 2, Flux, Z-Image, Qwen-Image)**: their input is not scaled for the sigma they are told, so a lower sigma alone also tells them the image is brighter than the latent shows. Models differ in how much they believe it, and the daemon works differently on each: on Anima the lowered sigma alone washed 2B out at `+0.1` (Laplacian `0.88` of off) and burnt it in at `-0.1` (`1.10`), and recomposed the scene on 3.8B; with the model's input also scaled to the lowered sigma's signal level, so it sees what an SD model sees (the image as it is, with less noise), `+0.1` adds detail and `-0.1` smooths. Lumina 2, Flux and Z-Image leave the noise they are not told about in the image as detail with the lowered sigma alone, and scaled the daemon does next to nothing on them. So the mode follows the model's family, as measured with the daemon forced to each mode at `±0.1` on txt2img, img2img (denoising strength `0.3`-`0.9`) and a `1.5x` Hires pass, Laplacian of off: **Anima** (2B, its Q8 GGUF, 3.8B v1.1) scaled: `1.03`-`1.07` / `0.85`-`0.95` on txt2img, `1.01`-`1.06` / `0.92`-`0.98` on Hires, `0.98`-`1.00` / `1.00` on img2img (a pass that starts from an image changes less); the lowered sigma alone `0.85`-`0.99` at `+0.1`. **Qwen-Image** scaled: `0.99`-`1.01` either way; at larger amounts the lowered sigma alone shifts its tone (darker at `+`, brighter at `-`) and scaled holds it. **Z-Image Turbo** the lowered sigma alone: `1.00`-`1.07` / `0.94`-`1.00` on a photo and a portrait prompt; scaled `1.00`-`1.01`. **FLUX.1** the lowered sigma alone: dev `1.00`-`1.04` / `0.99`-`1.00`, scaled `0.99`-`1.01`; at schnell's 4 steps the daemon barely changes the image either way (`0.98`-`1.00`). **Lumina 2** the lowered sigma alone: `1.00`-`1.09` / `0.88`-`1.00`, scaled `1.00`-`1.02`. A flow model of another family (Chroma, FLUX.2, Qwen-Image 2.1 and the others not listed) measures it on its first model call of each pass, at a cost of three extra model calls per pass: how far the denoised image fades when the model is told `0.9` of its sigma with the same input, as a share of the fade of a model that reads its noise level from the sigma alone, probed from noise of its own; above `0.72` the input is scaled. That measurement is a rough guide, not a reliable one: on the listed families it read Anima `0.83`-`0.93` and Qwen-Image `0.81`-`0.86`, but Z-Image `0.65`-`0.67` on a photo prompt and `0.72`-`0.76` on a portrait one, FLUX.1 dev `0.79` on one Hires pass, and Hires passes spread `0.39`-`0.68` with the probe's noise on FLUX.1 schnell and Lumina 2, so on an unlisted family the mode can change with the prompt, the pass and the size.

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
