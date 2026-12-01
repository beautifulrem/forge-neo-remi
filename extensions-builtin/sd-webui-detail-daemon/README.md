# Detail Daemon

Built-in Forge Neo Remi extension (expand **Detail Daemon** in txt2img or img2img; default off) for adjusting image detail or smoothness during sampling without LoRAs or ControlNets. Works across SD 1.5, SDXL, Flux, Qwen-Image, and Anima, with support for multiple daemons and Hires. fix passes.

## How It Works

Detail Daemon scales the sampler's sigma (noise level) schedule over normalized sampling progress `(0, 1)`:

- **Positive amount** lowers sigma so the model denoises slightly less at those steps, leaving residual noise that later steps turn into finer detail.
- **Negative amount** raises sigma to smooth out fine detail.
- Keep early steps (composition/color) and final steps (cleanup) unadjusted so mid-to-late steps shape detail without breaking structure.
- **Flow models (Anima, Lumina 2, Flux, Z-Image, Qwen-Image)**: their input is not scaled for the sigma they are told, so a lower sigma alone also tells them the image is brighter than the latent shows. Models differ in how much they believe it. On its first model call of each pass (txt2img, img2img and each Hires pass) the daemon measures this, at a cost of three extra model calls per pass (on an 8-step Z-Image pass, 11 calls instead of 8): how far the denoised image fades when the model is told `0.9` of its sigma with the same input, as a share of the fade of a model that reads its noise level from the sigma alone. It probes from noise of its own, as a txt2img pass starts, so every pass of a model gets the same decision whatever image it starts from (probed from the start image, Anima 2B img2img read below the threshold at denoising strength `0.3`-`0.45` and lost detail). Above `0.72` the daemon also scales the model's input to the lowered sigma's signal level, so it sees what an SD model sees: the image as it is, with less noise. Measured on the first call of a txt2img pass (two seeds): Anima 2B `0.88`-`0.89`, Anima-3.8B `0.84`-`0.88` and Qwen-Image `0.81`-`0.84` are scaled; Lumina 2 `0.50`-`0.53`, Flux `0.60`-`0.61` and Z-Image `0.64` keep the lowered sigma alone. With the probe's own noise, on txt2img, img2img (denoising strength `0.3`-`0.9`) and a `1.5x` Hires pass: Anima 2B `0.85` (Hires `0.93`), Anima-3.8B `0.83`, Qwen-Image `0.81` (Hires `0.86`), Z-Image `0.65` (Hires `0.66`). On Anima the lowered sigma alone washed 2B out at `+0.1` (Laplacian `0.88` of off) and burnt it in at `-0.1` (`1.10`); 3.8B recomposed the scene and burnt a red streak in. Scaled, `+0.1` adds detail and `-0.1` smooths (2B `1.03` / `0.95`, 3.8B `1.07` / `0.85`). A pass that starts from an image changes less: on 2B `+0.1` read `0.99`-`1.00` of off on img2img and `1.01`-`1.04` on Hires (`-0.1`: `1.00` / `0.98`); the lowered sigma alone took detail away there instead (`0.86`-`0.99` at `+0.1`). Lumina 2, Flux and Z-Image leave the noise they are not told about in the image as detail (Lumina 2 `1.09` / `0.88`, Z-Image `1.03` / `0.97`, Flux `1.03` / `0.99`); scaled, the daemon did next to nothing on them and turned Flux slightly the wrong way. Qwen-Image's detail barely changes either way at `±0.1` (Laplacian `0.99`-`1.01` of off on txt2img, img2img and Hires); at larger amounts the told sigma alone shifts its tone (darker at `+`, brighter at `-`) and scaled it holds it. The threshold is calibrated on these models, not derived. Per-model structure does not decide it: every one of these models gets its latent unscaled, and how each reads the timestep (sigma, `1 - sigma`, `1000 * sigma`) does not order them.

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
