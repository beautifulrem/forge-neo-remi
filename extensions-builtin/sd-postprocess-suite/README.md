# Post Processing Suite

Built-in Forge Neo Remi extension (open **Post Processing Suite** in txt2img or img2img; pure `numpy` + `Pillow`, zero extra dependencies) providing a reorderable stack of pixel-space image effects.

## Usage & Execution Points

1. Enable the master **Post Processing Suite** toggle.
2. Expand any category, enable stages, and set each stage's **Order** (lower runs first; spaced defaults `5, 10, 20, ...` leave room to insert stages).
3. **img2img — Apply post-processing to**:
   - **Final output** (default, same as txt2img): runs in `postprocess_image_after_composite` before saving, baking effects into saved files, gallery, and API results.
   - **img2img input (pre-diffusion)**: cleans/grades the upscaled init image before latent encoding (skipped for inpaint *only masked* full-res and latent resize).
   - **Both**: runs on both pre-diffusion input and final output.
4. **Post-process and send to img2img** (txt2img only, `pp-send` widget): applies current settings server-side to the active stage image and sends the result to img2img.

Active stages save to PNG metadata as `PP Suite` (or `PP Suite (input)`). Pasting restores the exact stages, orders, and values (unrecorded stages turn off; LUT files must be re-selected because metadata stores only the filename).

## Presets

Stored per-stage as JSON under `<data>/extension-data/sd-postprocess-suite/presets/` (**Save**, **Load**, **Delete**, **Refresh**). Uploaded LUTs are copied into `presets/luts/` so presets survive temp-upload cleanup. Unknown/missing stage keys are handled gracefully across versions; the img2img *Apply to* selector is excluded so presets stay portable between tabs.

## Stages

| Category | Stages |
|---|---|
| Cleanup & Optics | Descreen/De-halftone (FFT notch), Lens Distortion, Chromatic Aberration, Vignette, Bloom/Glow, Halation |
| Color & Tone | Tone (exposure/contrast/levels/gamma/highlights/shadows), Color (saturation/vibrance/hue/temp/tint), 3-way Color Balance, Split Toning, 3D LUT (`.cube`) |
| Detail | Blur (gaussian/box), Unsharp-mask Sharpen |
| Film & Texture | Film Grain (mono/color, size, shadow-weighted), Noise, Scanlines |
| Stylize | Sepia, Duotone, Posterize, Pixelate, Edge Detect, Pencil Sketch, Comic/Cel |
| Overlays | Light Leak, Lens Flare |
| Output | JPEG Crush |

**Descreen stage**: removes periodic halftone/grid artifacts (e.g. from Qwen-Image) via 2D FFT notch filtering outside a protected low-frequency core. `luma` is faster and color-safe; `rgb` is stronger. Raise *Strength* or lower *Peak threshold* for stubborn grids; raise *Protect low-freq radius* if fine detail blurs.

## Extending

Add an entry to `STAGES` in `lib_postprocess/pipeline.py`, handle it in `apply_stage` (and `lib_postprocess/effects.py` if new), and add its labels to `localizations/zh_CN.json` (checked by `tests/`). UI `params()` (`<stage>_<param>`) and argument plumbing generate automatically from `STAGES`.
