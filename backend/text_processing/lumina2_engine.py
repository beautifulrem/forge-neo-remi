# https://github.com/Comfy-Org/ComfyUI/blob/v0.36.0/comfy/text_encoders/lumina2.py

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.prompt_parser import SdConditioning

import torch

from modules.shared import opts

from ._comfy import INF, ComfyTextEngine, SDClipModel, SDTokenizer


class Gemma22BEngine(ComfyTextEngine):
    supports_emphasis = True

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="hidden", layer_idx=-2, special_tokens={"start": 2, "pad": 0}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1)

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
