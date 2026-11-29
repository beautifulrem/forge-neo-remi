# SD Forge Negative Prompt in Prompt (NegPip)

Built-in Forge Neo Remi extension implementing **NegPip** for **SD1**, **SDXL**, and **Anima**, letting you assign negative weights inside the positive prompt (or positive weights inside the negative prompt).

## Usage

- Add `(foo:-1.0)` in the **positive prompt** to suppress a concept.
- Add `(bar:-1.0)` in the **negative prompt** to enforce a concept.
- **SD1 / SDXL limits**: negative weights wrapping nested groups (`(red, (dog):-1)`) or prompt editing (`(dog [big:small:5]:-1)`), as well as batches whose prompts weight different negative targets at the same step, fall back to Forge's native weighting (recorded in infotext). **Anima** handles all of these per prompt.

## Examples

| Base | `(aqua hair:-1.0)` in Positive Prompt | `(aqua hair:1.5)` in Negative Prompt |
|---|---|---|
| <img src="./img/off.webp" width="256"> | <img src="./img/negpip.webp" width="256"> | <img src="./img/neg.webp" width="256"> |

```text
masterpiece, best quality, high quality, 1girl, solo, hatsune miku, vocaloid, casual, looking at viewer, smile, simple background, white background,
anime screenshot, anime coloring, screencap, flat color, masterpiece, best quality, very aesthetic, absurdres, aesthetic, detailed, beautiful color, amazing quality, highres, safe
Negative prompt: (signature), worst quality, bad quality, low quality, text, name, watermark, (hdr, cinematic, high contrast), logo, username, bad anatomy, bad proportions, extra limbs, extra digit, extra legs, extra legs and arms, disfigured, missing arms, too many fingers, fused fingers, missing fingers, unclear eyes, censored
```
