# https://github.com/Comfy-Org/ComfyUI/blob/v0.36.0/comfy/text_encoders/ernie.py

import torch

from ._comfy import INF, ComfyTextEngine, SDClipModel, SDTokenizer


class Wrap:

    def __init__(self, tokenizer):
        self.model = tokenizer

    def __call__(self, text: str, *args, **kwargs):
        z: torch.Tensor = self.model(text=text)["input_ids"]
        return {"input_ids": z.squeeze(0).tolist()}

    def __getattr__(self, name):
        return getattr(self.model, name)


class Ministral3Engine(ComfyTextEngine):
    wrap_tokenize = True

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="hidden", layer_idx=-2, special_tokens={"start": 1, "pad": 0}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(Wrap(tokenizer), pad_with_end=False, has_end_token=False, pad_to_max_length=False, pad_token=11, start_token=1, max_length=INF, min_length=1, pad_left=True, disable_weights=True)
