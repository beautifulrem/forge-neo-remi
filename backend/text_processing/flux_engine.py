# https://github.com/Comfy-Org/ComfyUI/blob/v0.36.0/comfy/text_encoders/flux.py

import types
from functools import wraps

from ._comfy import INF, ComfyTextEngine, SDClipModel, SDTokenizer, gen_empty_tokens


class T5XXLEngine(ComfyTextEngine):
    supports_emphasis = True

    def __init__(self, text_encoder, tokenizer, *, is_chroma: bool = False):
        self.text_encoder = SDClipModel(text_encoder.transformer, layer="last", layer_idx=None, special_tokens={"end": 1, "pad": 0}, enable_attention_masks=False, return_attention_masks=False)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, pad_to_max_length=False, max_length=INF, min_length=1 if is_chroma else 256)

        if is_chroma:

            @wraps(gen_empty_tokens)
            def _gen_empty_tokens(self, special_tokens: dict, *args, **kwargs):
                special_tokens = special_tokens.copy()
                special_tokens.pop("end")
                return gen_empty_tokens(special_tokens, *args, **kwargs)

            self.text_encoder.gen_empty_tokens = types.MethodType(_gen_empty_tokens, self.text_encoder)
