# Spectrum vNext for Anima

Built-in Forge Neo Remi feature-forecasting accelerator. On Anima, forecasts hidden features immediately before the final DiT layer while still running timestep embedding, AdaLN final layer, unpatchify, and flow-prediction conversion on cached steps (avoiding stale denoised reuse). Non-Anima architectures fall back to whole-output forecasting like upstream Spectrum.

## Refresh Schedules

- **Window**: grows the step-skip window progressively.
- **SEA (auto-calibrated)**: gates skips with SeaCache's spectral-evolution-aware metric; first run per sampler/CFG/resolution calibrates and caches the threshold under `<data dir>/cache/spectrum-sea`.

Base, img2img (counting only executed denoise steps), and Hires. fix passes maintain independent step counts, forecasts, and SEA state.

## Compatibility Policies & Memory

- **Conservative** *(default)*: forecasts standard 1-branch or 2-branch CFG calls (including VRAM-split sequential uncond/cond calls), invalidates on latent-shape or conditioning changes, and rejects unknown wrappers. Tracks per-branch history so negative-prompt drop-out (early/late skip, CFG 1) or mid-pass block swaps (e.g. Moss-Image SLG) rebuild only the affected branch.
- **Strict**: keeps every step actual (retains option for API/infotext compatibility until Forge exposes per-conditioning UUIDs).
- **Legacy / fastest**: explicit quality-risk opt-in for complex wrapper chains.
- **Peak VRAM**: requires at least `Polynomial Degree + 2` history frames; computes regression weights in history space and accumulates features sequentially to avoid a second stacked tensor.

## License & Credits

Adapted from Spectrum (`hanjq17/Spectrum`), `sorryhyun/ComfyUI-Spectrum-KSampler`, and `ruwwww/comfyui-spectrum-sdxl` (MIT); see `NOTICE`.
