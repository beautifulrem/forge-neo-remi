# https://github.com/Comfy-Org/ComfyUI/blob/v0.38.0/comfy/text_encoders/qwen_image21.py

import numbers
import types
from functools import wraps

import torch

from backend.args import dynamic_args

from ._comfy import INF, TOKEN_WEIGHTS, ComfyTextEngine, SDClipModel, SDTokenizer, inject_image_tokens


class Qwen3VL8BEngine(ComfyTextEngine):
    llama_template = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    vision_block = "<|vision_start|><|image_pad|><|vision_end|>"

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="hidden", layer_idx=-1, special_tokens={"pad": 151643}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=151643)
        self.image_spans = []

        orig = self.text_encoder.process_tokens

        @wraps(orig)
        def _process_tokens(_self, *args, **kwargs):
            embeds, attention_mask, num_tokens, embeds_info = orig(*args, **kwargs)
            self.image_spans = [(e["index"], e["size"]) for e in embeds_info if e["type"] == "image"]
            return embeds, attention_mask, num_tokens, embeds_info

        self.text_encoder.process_tokens = types.MethodType(_process_tokens, self.text_encoder)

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

    def _tokenize_with_weights(self, text: str, images: list[torch.Tensor]) -> TOKEN_WEIGHTS:
        prefix = " ".join(f"<image{i + 1}>{self.vision_block}" for i in range(len(images))) if images else ""
        tokens = self.tokenizer.tokenize_with_weights(self.llama_template.format(prefix + text), disable_weights=True)
        return inject_image_tokens(tokens, images, 151655)
