# SD Forge Negative Prompt in Prompt (NegPip)

Built-in Forge Neo Remi extension implementing **NegPip** for **SD1**, **SDXL**, and **Anima**, letting you assign negative weights inside the positive prompt (or positive weights inside the negative prompt).

## Usage

- Add `(foo:-1.0)` in the **positive prompt** to suppress a concept.
- Add `(bar:-1.0)` in the **negative prompt** to enforce a concept: upstream NegPiP's README says a negative weight there "will have a positive effect", the concept is pulled in as from the positive prompt, more weakly.
- **SD1 / SDXL limits**: negative weights wrapping nested groups (`(red, (dog):-1)`) or prompt editing (`(dog [big:small:5]:-1)`), as well as batches whose prompts weight different negative targets at the same step, fall back to Forge's native weighting (recorded in infotext). **Anima** handles all of these per prompt.
- **Anima weights**: a negative weight's size counts, as on SD. Anima normalizes the attention keys of its text tokens, so on its own `(red:-1.5)` had the attention logits of `(red:-1)`, too weak to remove a red dress the prompt asks for. NegPiP scales a negative token's key by its weight after that normalization, up to `2`: a larger key broke 2B's image at `-2.5` (a collage), where SDXL's stays whole. The depth-expanded models (more than 2B's 28 blocks: Anima-2.9B, Anima-3.8B) take a key `4/3` larger, a calibration measured on 3.8B, where `-1.5` left the dress red that it removes on 2B. The cause is not the depth but the text path both releases retrain (2.9B its LLM adapter, 3.8B its text encoder): the copied blocks are 2B's, zeroing 2.9B's inserted blocks kept its threshold, and swapping the adapter between 2B and 2.9B moved the threshold with it. The retrained text path holds the prompt's own red more strongly, so the negative weight has more to undo. On 2.9B the key that removes the dress's red is `1.5`-`1.75` (2B `1.25`-`1.5`); the gain gives it `2` at `-1.5`, red removed with the image whole. Measured with "a girl in a red dress" (two seeds): on 2B `-1.5` to `-3` and on 3.8B `-1.5` to `-2.5` turn the dress another colour with the scene intact; `-1` keeps it red on 3.8B.
- **Anima, negative prompt**: SD's NegPiP keeps a negative-weighted token in the uncond with its value negated; on Anima that did nothing at `-1.5` (`(aqua hair:-1.5)` left the hair dark) and washed 2B's image out to blank white at `-2.5`. So on Anima such text moves to the positive side: it leaves the negative prompt and the positive prompt's pass attends to it, with its value at a quarter of its weight, set to SDXL's NegPiP. Measured as the share of the colour `aqua hair` in the positive prompt brings in (4 seeds, CFG 7): SDXL `0.44` / `0.51` / `0.51` at `-1.5` / `-2` / `-2.5` (per seed from aqua eyes and a cyan cast to the whole hair); Anima 2B `0.14` / `0.54` / `0.71`: at `-1.5` a teal or grey-teal tint on 3 of 4 seeds, at `-2` and `-2.5` aqua hair, image intact; Anima-3.8B (2 seeds) `0.18` / `0.73` / `0.99`. The shapes differ: SDXL's share barely changes with the weight, Anima's starts at a threshold and grows, so `-1.5` does less than on SDXL and `-2.5` more. SDXL's share also falls with CFG (`0.17` at CFG 4.5), Anima's does not (CFG 3 and 6 alike). `(red:-1.5)` with a white dress keeps the dress white, as on SDXL. At half its weight Anima brought in about twice SDXL's share (`0.83` to `1.13`); at its full weight the moved text took the scene over (a red flower field), and with the key scaled as well it broke the image at `-2`.

## Examples

| Base | `(aqua hair:-1.0)` in Positive Prompt | `(aqua hair:1.5)` in Negative Prompt |
|---|---|---|
| <img src="./img/off.webp" width="256"> | <img src="./img/negpip.webp" width="256"> | <img src="./img/neg.webp" width="256"> |

```text
masterpiece, best quality, high quality, 1girl, solo, hatsune miku, vocaloid, casual, looking at viewer, smile, simple background, white background,
anime screenshot, anime coloring, screencap, flat color, masterpiece, best quality, very aesthetic, absurdres, aesthetic, detailed, beautiful color, amazing quality, highres, safe
Negative prompt: (signature), worst quality, bad quality, low quality, text, name, watermark, (hdr, cinematic, high contrast), logo, username, bad anatomy, bad proportions, extra limbs, extra digit, extra legs, extra legs and arms, disfigured, missing arms, too many fingers, fused fingers, missing fingers, unclear eyes, censored
```
