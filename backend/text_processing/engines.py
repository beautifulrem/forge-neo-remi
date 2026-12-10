"""Consolidated single-class ComfyUI-derived text engines for DiT architectures."""

from __future__ import annotations

import numbers
import types
from functools import wraps
from typing import TYPE_CHECKING

import torch

from backend.args import dynamic_args
from modules.shared import opts

from ._comfy import (
    TOKEN_WEIGHTS,
    ComfyTextEngine,
    SDClipModel,
    SDTokenizer,
    Wrap,
    find_qwen_template_end,
    gen_empty_tokens,
    inject_image_tokens,
)

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning


class QwenVLTextEngine(ComfyTextEngine):
    """Shared base for Qwen-VL multi-image text engines (Krea 2, MOSS-Image, Qwen-Image-2.1)."""

    vision_block = "<|vision_start|><|image_pad|><|vision_end|>"
    _layer: str | list[int] = "last"
    _layer_idx: int | None = None
    _pad_token: int = 151643
    _image_token_id: int = 151655

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(
            text_encoder,
            layer=self._layer,
            layer_idx=self._layer_idx,
            special_tokens={"pad": self._pad_token},
            layer_norm_hidden_state=False,
            enable_attention_masks=True,
            return_attention_masks=True,
        )
        self.tokenizer = SDTokenizer.unpadded(tokenizer, pad_token=self._pad_token)

    def _image_prefix(self, count: int) -> str:
        return self.vision_block * count

    def _tokenize_with_weights(self, text: str, images: list[torch.Tensor]) -> TOKEN_WEIGHTS:
        prefix = self._image_prefix(len(images)) if images else ""
        tokens = self.tokenizer.tokenize_with_weights(self.llama_template.format(prefix + text), disable_weights=True)
        return inject_image_tokens(tokens, images, self._image_token_id)


class Ministral3Engine(ComfyTextEngine):
    wrap_tokenize = True

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="hidden", layer_idx=-2, special_tokens={"start": 1, "pad": 0}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer.unpadded(Wrap(tokenizer), has_start_token=True, pad_token=11, start_token=1, pad_left=True, disable_weights=True)


class T5XXLEngine(ComfyTextEngine):
    supports_emphasis = True

    def __init__(self, text_encoder, tokenizer, *, is_chroma: bool = False):
        self.text_encoder = SDClipModel(text_encoder.transformer, layer="last", layer_idx=None, special_tokens={"end": 1, "pad": 0}, enable_attention_masks=False, return_attention_masks=False)
        self.tokenizer = SDTokenizer.unpadded(tokenizer, has_end_token=True, min_length=1 if is_chroma else 256)
        if is_chroma:

            @wraps(gen_empty_tokens)
            def _gen_empty_tokens(self, special_tokens: dict, *args, **kwargs):
                special_tokens = special_tokens.copy()
                special_tokens.pop("end")
                return gen_empty_tokens(special_tokens, *args, **kwargs)

            self.text_encoder.gen_empty_tokens = types.MethodType(_gen_empty_tokens, self.text_encoder)


class Qwen3_4B_8B_Engine(ComfyTextEngine):
    llama_template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer=[9, 18, 27], layer_idx=None, special_tokens={"pad": 151643}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer.unpadded(tokenizer, min_length=512, pad_token=151643)

    def _encode_one(self, line: str) -> torch.Tensor:
        chunk = self.tokenizer.tokenize_with_weights(line, disable_weights=True)
        cond = self.text_encoder.encode_token_weights(chunk)[0]
        cond = torch.stack((cond[:, 0], cond[:, 1], cond[:, 2]), dim=1)
        return cond.movedim(1, 2).reshape(cond.shape[0], cond.shape[2], -1)

    def __call__(self, texts: list[str]) -> list[torch.Tensor]:
        return self._encode_cached(texts, self._encode_one, prep_line=self.llama_template.format)


class Qwen3VL4BEngine(QwenVLTextEngine):
    llama_template = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    _layer = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]

    def __call__(self, texts: list[str], images: list[torch.Tensor] = ()) -> list[torch.Tensor]:
        def encode(line: str) -> torch.Tensor:
            chunk = self._tokenize_with_weights(line.strip(), images)
            cond = self.text_encoder.encode_token_weights(chunk)[0]
            template_end = find_qwen_template_end(chunk[0], cond.shape[2])
            return cond[:, :, template_end:].permute(0, 2, 1, 3).reshape(-1, 12, 2560)

        return self._encode_cached(texts, encode, append=True)


class Qwen359BEngine(QwenVLTextEngine):
    llama_template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    _pad_token = 248044
    _image_token_id = 248056

    def __init__(self, text_encoder, tokenizer):
        self._moss_adapter = getattr(text_encoder, "moss_encoder_adapter", None)
        self._moss_gather_order: tuple[int, ...] | None = None
        if self._moss_adapter is not None:
            layer_arg, self._moss_gather_order = self._moss_adapter.comfy_tap_plan(getattr(text_encoder, "num_layers", 32))
            self._layer = layer_arg
        super().__init__(text_encoder, tokenizer)
        self._moss_adapter_token = self._moss_adapter.cache_token if self._moss_adapter is not None else None

    def _image_prefix(self, count: int) -> str:
        return "".join(f"Picture {i + 1}: {self.vision_block}" for i in range(count))

    def _encode_one(self, line: str, images: list[torch.Tensor]) -> torch.Tensor:
        cond = self.text_encoder.encode_token_weights(self._tokenize_with_weights(line, images))[0]
        if self._moss_adapter is not None:
            cond = self._moss_adapter.project(cond, gather_order=self._moss_gather_order)
        return cond

    def __call__(self, texts: list[str], images: list[torch.Tensor] = ()) -> list[torch.Tensor]:
        current_adapter = getattr(getattr(self.text_encoder, "transformer", None), "moss_encoder_adapter", self._moss_adapter)
        current_token = current_adapter.cache_token if current_adapter is not None else None
        if current_token != self._moss_adapter_token:
            self._moss_adapter = current_adapter
            self._moss_adapter_token = current_token
            if current_adapter is not None:
                layer_arg, self._moss_gather_order = current_adapter.comfy_tap_plan(getattr(self.text_encoder.transformer, "num_layers", 32))
                self.text_encoder.layer = layer_arg
            else:
                self._moss_gather_order = None
                self.text_encoder.layer = "last"
        return self._encode_cached(
            texts,
            lambda line: self._encode_one(line, images),
            prep_line=lambda line: line.strip() or " ",
        )


class Qwen3VL8BEngine(QwenVLTextEngine):
    llama_template = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    _layer = "hidden"
    _layer_idx = -1

    def __init__(self, text_encoder, tokenizer):
        super().__init__(text_encoder, tokenizer)
        self.image_spans = []
        orig = self.text_encoder.process_tokens

        @wraps(orig)
        def _process_tokens(_self, *args, **kwargs):
            embeds, attention_mask, num_tokens, embeds_info = orig(*args, **kwargs)
            self.image_spans = [(e["index"], e["size"]) for e in embeds_info if e["type"] == "image"]
            return embeds, attention_mask, num_tokens, embeds_info

        self.text_encoder.process_tokens = types.MethodType(_process_tokens, self.text_encoder)

    def _image_prefix(self, count: int) -> str:
        return " ".join(f"<image{i + 1}>{self.vision_block}" for i in range(count))

    def __call__(self, texts: list[str], images: list[torch.Tensor] = ()) -> list[torch.Tensor]:
        def encode(line: str) -> torch.Tensor:
            chunk = self._tokenize_with_weights(line, images)
            cond = self.text_encoder.encode_token_weights(chunk)[0]
            im_starts, offset, spans = [], 0, iter(self.image_spans)
            for i, (t, *_) in enumerate(chunk[0]):
                if isinstance(t, numbers.Integral):
                    if t == 151644:
                        im_starts.append(i + offset)
                elif isinstance(t, dict) and t.get("type") == "image":
                    offset += next(spans, (0, 1))[1] - 1
            keep = torch.ones(cond.shape[1], dtype=torch.bool)
            keep[: im_starts[1] if len(im_starts) > 1 else 0] = False

            if len(images) > 0:
                slots = []
                for start, size in self.image_spans:
                    keep[start : start + size] = False
                    slots.append(int(keep[:start].sum()))
                dynamic_args.image_slots = slots.copy()

            return cond[:, keep.to(cond.device)]

        return self._encode_cached(texts, encode, prep_line=lambda line: line.strip() or " ")


class Gemma22BEngine(ComfyTextEngine):
    supports_emphasis = True

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="hidden", layer_idx=-2, special_tokens={"start": 2, "pad": 0}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer.unpadded(tokenizer, has_start_token=True)

    def __call__(self, texts: "SdConditioning") -> list[torch.Tensor]:
        is_neg = texts.is_negative_prompt
        return self._encode_cached(
            texts,
            lambda line: self.text_encoder.encode_token_weights(self._tokenize_line(line))[0],
            prep_line=lambda line: self._process_template(line, is_neg),
        )

    @staticmethod
    def _process_template(text: str, is_negative: bool) -> str:
        if "<Prompt Start>" in text:
            return text
        return "\n".join([opts.neta_template_negative if is_negative else opts.neta_template_positive, text])


PIXELDIT_MAX_LENGTH = 300
PIXELDIT_CHI_PROMPT = (
    'Given a user prompt, generate an "Enhanced prompt" that provides detailed visual descriptions '
    "suitable for image generation. Evaluate the level of detail in the user prompt:\n"
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, "
    "and spatial relationships to create vivid and concrete scenes.\n"
    "- If the prompt is already detailed, refine and enhance the existing details slightly without "
    "overcomplicating.\n"
    "Here are examples of how to transform or refine prompts:\n"
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, "
    "sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.\n"
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring "
    "glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus "
    "passing by towering glass skyscrapers.\n"
    "Please generate only the enhanced description for the prompt below and avoid including any "
    "additional commentary or evaluations:\n"
    "User Prompt: "
)


class Gemma22BITEngine(ComfyTextEngine):
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="last", layer_idx=None, special_tokens={"start": 2, "pad": 0}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer.unpadded(tokenizer, has_start_token=True)
        self.max_length_all = len(self.tokenize(PIXELDIT_CHI_PROMPT)) + PIXELDIT_MAX_LENGTH - 2

    def __call__(self, texts: list[str]) -> list[torch.Tensor]:
        return self._encode_cached(texts, lambda line: self.text_encoder.encode_token_weights(self._tokenize_with_weights(line))[0])

    def _tokenize_with_weights(self, text: str) -> TOKEN_WEIGHTS:
        if not text.strip():
            return self.tokenizer.tokenize_with_weights("", disable_weights=True, min_length=PIXELDIT_MAX_LENGTH)
        out = self.tokenizer.tokenize_with_weights(PIXELDIT_CHI_PROMPT + text, disable_weights=True, min_length=self.max_length_all)
        return [out[0][: self.max_length_all]]


class UMT5XXLEngine(ComfyTextEngine):
    supports_emphasis = True

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder.transformer, layer="last", layer_idx=None, special_tokens={"end": 1, "pad": 0}, enable_attention_masks=True, zero_out_masked=True)
        self.tokenizer = SDTokenizer.unpadded(tokenizer, min_length=512, pad_token=0)
