# https://github.com/Comfy-Org/ComfyUI/blob/v0.42.0/comfy/text_encoders/moss_image.py

import torch

from ._comfy import INF, TOKEN_WEIGHTS, ComfyTextEngine, SDClipModel, SDTokenizer, inject_image_tokens


class Qwen359BEngine(ComfyTextEngine):
    llama_template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    vision_block = "<|vision_start|><|image_pad|><|vision_end|>"

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="last", layer_idx=None, special_tokens={"pad": 248044}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=248044)

    def __call__(self, texts: list[str], images: list[torch.Tensor] = ()) -> list[torch.Tensor]:
        return self._encode_cached(
            texts,
            lambda line: self.text_encoder.encode_token_weights(self._tokenize_with_weights(line, images))[0],
            prep_line=lambda line: line.strip() or " ",
        )

    def _tokenize_with_weights(self, text: str, images: list[torch.Tensor]) -> TOKEN_WEIGHTS:
        prefix = "".join(f"Picture {i + 1}: {self.vision_block}" for i in range(len(images))) if images else ""
        tokens = self.tokenizer.tokenize_with_weights(self.llama_template.format(prefix + text), disable_weights=True)
        return inject_image_tokens(tokens, images, 248056)
