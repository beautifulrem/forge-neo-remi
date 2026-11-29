# Bria Fibo 2.0 text encoder: Qwen3-VL-4B, 15 hidden layers at unit RMS in six 7680-dim bundles
# https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/bria_fibo2/pipeline_bria_fibo2.py
# https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/text_encoders/fibo2.py

import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from backend.args import dynamic_args
from backend.text_processing import emphasis

from ._comfy import EMBEDDINGS, INF, TOKEN_WEIGHTS, SDClipModel, SDTokenizer

VISION_MARKER = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_PAD = 151655
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
# the null caption Fibo 2.0 was trained with for classifier-free guidance, the negative of an empty negative prompt
NULL_CAPTION = '{"short_description":"","objects":[],"background_setting":"","lighting":{},"aesthetics":{},"photographic_characteristics":{},"style_medium":"","context":"","artistic_style":""}'

BUNDLE_LAYERS = ((9, 20, 31), (5, 16, 27), (7, 18, 29), (9, 20, 31), (11, 22, 33), (13, 24, 35))
TAP_LAYERS = sorted({layer for bundle in BUNDLE_LAYERS for layer in bundle})
BUNDLE_INDEX = [TAP_LAYERS.index(layer) for bundle in BUNDLE_LAYERS for layer in bundle]
CONTEXT_DIM = len(BUNDLE_LAYERS) * 3 * 2560

SCORES = ("aesthetic_score", "preference_score")
# a generation runs its steps above this noise level on the caption without the images of its text
TEXT_IMAGES_MAX_SIGMA = 0.9
TEXT_ENCODER_IMAGE_SIZE = 768


def dumps(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _empty(value) -> bool:
    if isinstance(value, float):
        return math.isnan(value)
    return value is None or (isinstance(value, (str, dict, list)) and not value)


def _clean(value):
    if isinstance(value, dict):
        value = {k: _clean(v) for k, v in value.items()}
        return {k: v for k, v in value.items() if not _empty(v)}
    if isinstance(value, list):
        return [v for v in map(_clean, value) if not _empty(v)]
    return value


def parse_prompt(prompt: str) -> tuple[dict | str | None, str | None]:
    """The caption as training saw it, and the edit instruction; a prompt that isn't a JSON object comes back as it is."""
    try:
        caption = json.loads(prompt)
    except (json.JSONDecodeError, TypeError):
        return prompt, None
    if not isinstance(caption, dict):
        return prompt, None
    instruction = caption.pop("edit_instruction", None)
    if "structured_caption" in caption:
        caption = caption.pop("structured_caption")
        if not isinstance(caption, dict):
            return caption or None, instruction

    keys = set(caption)
    caption = _clean({key: {k: v for k, v in value.items() if k not in SCORES} if isinstance(value, dict) else value for key, value in caption.items() if key not in SCORES})
    # exactly a short_description and a text_render list keeps both, the list even when empty: the image has no text
    if keys == {"short_description", "text_render"}:
        caption = {"short_description": caption.get("short_description") or "", "text_render": caption.get("text_render") or []}
    return caption or None, instruction


def text_entries(caption) -> list[dict]:
    if not isinstance(caption, dict):
        return []
    return [e for e in caption.get("text_render") or [] if isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"]]


def build_prompt(prompt: str, num_images: int = 0, text_images: bool = True) -> tuple[str, list[str]]:
    """The text Qwen3-VL reads (before the chat template) and the texts to draw as images, in marker order after the
    images to edit. ``text_images=False`` is the caption a generation starts from: each text entry's marker empty."""
    caption, instruction = parse_prompt(prompt)
    if num_images > 0 and instruction is None:
        caption, instruction = None, prompt
    entries = text_entries(caption)
    for entry in entries:
        entry["image_tokens"] = VISION_MARKER if text_images else ""

    if num_images > 0:
        edit = {"image": VISION_MARKER} if num_images == 1 else {f"image_{k}": VISION_MARKER for k in range(1, num_images + 1)}
        if caption:
            edit["structured_caption"] = caption
        edit["edit_instruction"] = instruction
        text = dumps(edit)
    elif isinstance(caption, str):
        text = caption
    else:
        text = dumps(caption or {})
    return text, [e["text"] for e in entries] if text_images else []


def _has_glyph(font, notdef, character) -> bool:
    # a font without the glyph draws its notdef box, the one it draws for U+FFFE, which no font has
    try:
        mask = font.getmask(character)
    except (OSError, ValueError):
        return True
    return not (mask.size == notdef.size and bytes(mask) == bytes(notdef))


_FONT = None


def draw_text_image(text: str) -> torch.Tensor:
    """A text_render entry's text as training drew it: Pillow's built-in font at 20 px, black on white, one line,
    whitespace collapsed, split every 256 characters. (1, H, W, 3) in [0, 1]."""
    global _FONT
    if _FONT is None:
        _FONT = ImageFont.load_default(20)
    font = _FONT
    line = " ".join(text.split())
    lines = [line[i : i + 256] for i in range(0, len(line), 256)] or [""]
    notdef = font.getmask(chr(0xFFFE))
    if all(ord(c) < 128 or _has_glyph(font, notdef, c) for c in set(line)):
        min_box = font.getbbox("Ag")
        boxes = [font.getbbox(each or " ") for each in lines]
        heights = [max(1, min_box[3] - min_box[1], box[3] - box[1]) for box in boxes]
        width = max([1] + [box[2] - box[0] for box in boxes])
        origins, anchor = [(2 - box[0], -box[1]) for box in boxes], None
    else:
        ascent, descent = font.getmetrics()
        lines = [each or " " for each in lines]
        heights = [max(1, ascent + descent)] * len(lines)
        width = max(max(1, round(font.getlength(each))) for each in lines)
        origins, anchor = [(2.0, ascent)] * len(lines), "ls"

    image = Image.new("RGB", (width + 4, sum(heights) + 4 * len(lines)), "white")
    draw = ImageDraw.Draw(image)
    y = 2
    for each, (x, dy), height in zip(lines, origins, heights):
        draw.text((x, y + dy), each, font=font, fill=(0, 0, 0), anchor=anchor)
        y += height + 4
    return torch.from_numpy(np.array(image)).float().div(255.0).unsqueeze(0)


def resize_8bit(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(B, H, W, C) antialiased bicubic, rounded to 8 bit as PIL and Qwen3-VL's processor resize."""
    image = F.interpolate(image.movedim(-1, 1), size=(height, width), mode="bicubic", antialias=True)
    return image.mul(255.0).round().clamp(0, 255).div(255.0).movedim(1, -1)


def thumbnail(image: torch.Tensor, size: int = TEXT_ENCODER_IMAGE_SIZE) -> torch.Tensor:
    """Qwen3-VL sees each image to edit at most ``size`` pixels a side, as in training."""
    scale = size / max(image.shape[1], image.shape[2])
    if scale >= 1:
        return image
    return resize_8bit(image, max(1, round(image.shape[1] * scale)), max(1, round(image.shape[2] * scale)))


def smart_resize(height: int, width: int, factor: int = 32, min_pixels: int = 3136, max_pixels: int = 1605632) -> tuple[int, int]:
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def to_qwen_grid(image: torch.Tensor) -> torch.Tensor:
    """The processor's 32 pixel grid, so the vision tower's own bilinear resize is a no-op."""
    size = smart_resize(image.shape[1], image.shape[2])
    if tuple(image.shape[1:3]) == size:
        return image
    return resize_8bit(image, *size)


def trained_size(aspect_ratio: float, area: int = 1024 * 1024, multiple: int = 16) -> tuple[int, int]:
    """Bria's (width, height) for an aspect ratio: of the multiples of 16 within 10% of ``area``, the least cropping,
    then the closest to ``area``."""
    min_side = 4 * multiple
    sizes = [(w, h) for w in range(min_side, 2 * area // min_side, multiple) for h in range(max(min_side, multiple * math.ceil(0.9 * area / w / multiple)), multiple * math.floor(1.1 * area / w / multiple) + 1, multiple)]
    return min(sizes, key=lambda s: (round(1 - min(s[0] / s[1] / aspect_ratio, aspect_ratio * s[1] / s[0]), 9), abs(s[0] * s[1] - area), -s[0]))


def crop_to(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """(B, H, W, C) scaled to cover ``width`` x ``height`` (lanczos-like antialiased bicubic) and center cropped, as
    Fibo 2.0's training cropped the images to edit."""
    h, w = image.shape[1], image.shape[2]
    if (w, h) == (width, height):
        return image
    scale = max(height / h, width / w)
    rh, rw = math.ceil(h * scale), math.ceil(w * scale)
    image = resize_8bit(image, rh, rw)
    top, left = (rh - height) // 2, (rw - width) // 2
    return image[:, top : top + height, left : left + width]


class Fibo2TextEngine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer=TAP_LAYERS, layer_idx=None, special_tokens={"pad": 151643}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=151643)

    @property
    def emphasis(self) -> "emphasis.Emphasis":
        return emphasis.EmphasisNone()

    @staticmethod
    def chat(text: str, negative: bool = False) -> str:
        if negative:
            # the negative is text only, encoded as written, not cleaned like a caption; empty is the null caption
            return TEMPLATE.format(text if text.strip() else NULL_CAPTION)
        if text.strip() == "":
            return TEMPLATE.format(NULL_CAPTION)
        return TEMPLATE.format(build_prompt(text)[0])

    def tokenize(self, texts: str | list[str]) -> EMBEDDINGS | list[EMBEDDINGS]:
        if isinstance(texts, str):
            return self.tokenizer.tokenizer(self.chat(texts))["input_ids"]
        return [self.tokenizer.tokenizer(self.chat(t))["input_ids"] for t in texts]

    def _tokenize_with_images(self, text: str, images: list[torch.Tensor]) -> TOKEN_WEIGHTS:
        tokens = self.tokenizer.tokenize_with_weights(text, disable_weights=True)
        count = 0
        for r in tokens:
            for i in range(len(r)):
                if isinstance(r[i][0], (int, float)) and r[i][0] == IMAGE_PAD and count < len(images):
                    r[i] = ({"type": "image", "data": images[count], "original_type": "image"},) + r[i][1:]
                    count += 1
        return tokens

    def encode(self, text: str, images: list[torch.Tensor] = ()) -> torch.Tensor:
        """``text`` in the chat template, ``images`` (1, H, W, 3) in marker order: the (seq, 46080) context."""
        images = [to_qwen_grid(image[..., :3]) for image in images]
        out = self.text_encoder.encode_token_weights(self._tokenize_with_images(text, images))[0]  # (1, 15, seq, 2560)
        out = out.float()
        out = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        out = out.to(torch.bfloat16)
        return out[0, BUNDLE_INDEX].permute(1, 0, 2).flatten(1)

    def __call__(self, texts: list[str], images: list[torch.Tensor] = (), negative: bool = False) -> list[torch.Tensor | dict]:
        """One cond per line: the context, or, for a generation whose caption has text to draw, a dict that also
        carries ``fibo_base_context``, the caption without the images of its text the noisiest steps run on."""
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"

        images = [thumbnail(image[..., :3]) for image in images]
        zs, cache = [], {}
        for line in texts:
            if line not in cache:
                if negative or line.strip() == "":
                    cache[line] = self.encode(self.chat(line, negative=True))
                else:
                    text, drawn = build_prompt(line, len(images))
                    cond = self.encode(TEMPLATE.format(text), [*images, *map(draw_text_image, drawn)])
                    if drawn and not images:
                        base = self.encode(TEMPLATE.format(build_prompt(line, text_images=False)[0]))
                        cond = {"crossattn": cond, "fibo_base_context": base}
                    cache[line] = cond
            zs.append(cache[line])
        return zs
