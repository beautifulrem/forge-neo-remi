# JoyCaption

Built-in Remi WebUI page (`#/ext/joycaption`) for local image captioning with [JoyCaption Beta One](https://huggingface.co/fancyfeast/llama-joycaption-beta-one-hf-llava). Supports SFW and NSFW datasets equally for LoRA training (e.g. [Anima](https://huggingface.co/circlestone-labs/Anima)).

- Model loading, single-image captioning, and folder batch runs report live progress, can be cancelled, and queue cleanly behind active generations.
- PNG Info offers **Send to JoyCaption**, and Prompt Workshop can send downloaded post images directly to it.
- Batch folder captioning is disabled when `--hide-ui-dir-config` is set.

## Features

- **Single image** and **Batch (folder)** tabs (writes a `.txt` sidecar next to each image for kohya_ss, OneTrainer, etc.).
- **13 caption types** (Descriptive Formal/Casual, Straightforward, NSFW Descriptive, Booru Tags + Natural Language, Action-Focused, Character-Focused, Anthro / Furry Descriptive, Danbooru / e621 / Rule34 / Booru-like tag lists, and Booru Tags general-only), plus a **system prompt only** mode and an editor for your own types (saved to `models/joycaption/user_caption_types.json`).
- **81 extra options** (the official HF Space's 27, expanded and grouped by theme).
- **Length & sampling controls**: named buckets (`very short`–`very long`) or word count, custom prompt override, system prompt, temperature, top-p, top-k, and max new tokens.
- **Send to txt2img**: **Append to txt2img Prompt** (smart comma join) or **Replace txt2img Prompt** (pairs cleanly with **Prompt Anchor** so foundation tags stay intact).
- **Unload (free VRAM)** button to release GPU memory before image generation.

## Precision & Model Weights

| Mode | Approx. VRAM | Requirement |
|---|---|---|
| `bf16` (default) | ~17 GB | None |
| `int8` | ~10 GB | `bitsandbytes` |
| `nf4` | ~6 GB | `bitsandbytes` |

`bitsandbytes` is optional and never installed automatically: install it into the WebUI's environment (for example `venv/bin/python -m pip install bitsandbytes`, or `uv pip install --python venv/bin/python bitsandbytes` when launched with `--uv`) and restart. If it is not installed, only `bf16` is shown. On first load or caption, weights (~17 GB) download automatically via `huggingface_hub.snapshot_download()` to:

```text
<forge>/models/joycaption/llama-joycaption-beta-one-hf-llava/
```

To use an existing local copy, place `config.json`, `model-*.safetensors`, `model.safetensors.index.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `processor_config.json`, `preprocessor_config.json`, `chat_template.*`, and `generation_config.json` in that folder.

## Dataset Captioning Tips & Troubleshooting

- **Recommended training defaults**: **Descriptive (Formal)** or **Straightforward**, length `long`/`very long`, with extra options for avoiding meta phrases, omitting resolution, and optionally tagging `sfw`/`suggestive`/`nsfw`.
- **OOM**: click **Unload (free VRAM)** between captioning and image generation, or switch to `int8`/`nf4`.
- **Occasional refusals**: re-run or adjust the system prompt (Llama 3.1's base safety layer can occasionally trigger).

## Credits

- [fpgaminer/joycaption](https://github.com/fpgaminer/joycaption) and [fancyfeast/joy-caption-beta-one](https://huggingface.co/spaces/fancyfeast/joy-caption-beta-one) (model and caption prompts; see `NOTICE` and `LICENSE-APACHE-2.0`).
- [Haoming02/sd-webui-forge-classic (neo)](https://github.com/Haoming02/sd-webui-forge-classic).
