# https://github.com/Comfy-Org/ComfyUI/blob/v0.36.0/comfy/text_encoders/flux.py

import torch

from ._comfy import INF, ComfyTextEngine, SDClipModel, SDTokenizer


class Qwen3_4B_8B_Engine(ComfyTextEngine):
    llama_template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer=[9, 18, 27], layer_idx=None, special_tokens={"pad": 151643}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=512, pad_token=151643)

    def _encode_one(self, line: str) -> torch.Tensor:
        chunk = self.tokenizer.tokenize_with_weights(line, disable_weights=True)
        cond = self.text_encoder.encode_token_weights(chunk)[0]
        cond = torch.stack((cond[:, 0], cond[:, 1], cond[:, 2]), dim=1)
        return cond.movedim(1, 2).reshape(cond.shape[0], cond.shape[2], -1)

    def __call__(self, texts: list[str]) -> list[torch.Tensor]:
        return self._encode_cached(texts, self._encode_one, prep_line=self.llama_template.format)
