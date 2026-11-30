# SD Forge Negative Prompt in Prompt (NegPip)

Built-in Forge Neo Remi extension implementing **NegPip** for **SD1**, **SDXL**, and **Anima**, letting you assign negative weights inside the positive prompt (or positive weights inside the negative prompt).

## Usage

- Add `(foo:-1.0)` in the **positive prompt** to suppress a concept.
- Add `(bar:-1.0)` in the **negative prompt** to enforce a concept.
- **SD1 / SDXL limits**: negative weights wrapping nested groups (`(red, (dog):-1)`) or prompt editing (`(dog [big:small:5]:-1)`), as well as batches whose prompts weight different negative targets at the same step, fall back to Forge's native weighting (recorded in infotext). **Anima** handles all of these per prompt.
- **Anima weights**: a negative weight's size counts, as on SD. Anima normalizes the attention keys of its text tokens, so on its own `(red:-1.5)` had the attention logits of `(red:-1)`, too weak to remove a red dress the prompt asks for. NegPiP scales a negative token's key by its weight after that normalization, up to `2`: a larger key broke 2B's image at `-2.5` (a collage), where SDXL's stays whole. The depth-expanded models (more than 2B's 28 blocks, e.g. Anima-3.8B) take a key `4/3` larger, a calibration measured on 3.8B, where `-1.5` left the dress red that it removes on 2B (2.9B is not measured). Measured with "a girl in a red dress" (two seeds): on 2B `-1.5` to `-3` and on 3.8B `-1.5` to `-2.5` turn the dress another colour with the scene intact; `-1` keeps it red on 3.8B.
- **Anima, negative prompt**: SD's NegPiP keeps a negative-weighted token in the uncond with its value negated; on Anima that did nothing at `-1.5` (`(aqua hair:-1.5)` left the hair dark) and washed 2B's image out to blank white at `-2.5`. So on Anima such text moves to the positive side: it leaves the negative prompt and the positive prompt's pass attends to it, with its value at half its weight. `(aqua hair:-1.5)` to `-2.5` in the negative prompt then turn the hair aqua (2B, 3.8B, two seeds, image intact), close to `aqua hair` in the positive prompt; `(red:-1.5)` with a white dress keeps the dress white and adds a few red petals. SDXL does less: there the hair takes a teal tint and the white dress stays white. At its full weight the moved text took the scene over (a red flower field), and with the key scaled as well it broke the image at `-2`.

## Examples

| Base | `(aqua hair:-1.0)` in Positive Prompt | `(aqua hair:1.5)` in Negative Prompt |
|---|---|---|
| <img src="./img/off.webp" width="256"> | <img src="./img/negpip.webp" width="256"> | <img src="./img/neg.webp" width="256"> |

```text
masterpiece, best quality, high quality, 1girl, solo, hatsune miku, vocaloid, casual, looking at viewer, smile, simple background, white background,
anime screenshot, anime coloring, screencap, flat color, masterpiece, best quality, very aesthetic, absurdres, aesthetic, detailed, beautiful color, amazing quality, highres, safe
Negative prompt: (signature), worst quality, bad quality, low quality, text, name, watermark, (hdr, cinematic, high contrast), logo, username, bad anatomy, bad proportions, extra limbs, extra digit, extra legs, extra legs and arms, disfigured, missing arms, too many fingers, fused fingers, missing fingers, unclear eyes, censored
```
