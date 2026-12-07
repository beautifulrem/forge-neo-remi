# https://github.com/Comfy-Org/ComfyUI/blob/v0.36.0/comfy/text_encoders/krea2.py

import torch

from ._comfy import INF, TOKEN_WEIGHTS, ComfyTextEngine, SDClipModel, SDTokenizer, find_qwen_template_end, inject_image_tokens


class Qwen3VL4BEngine(ComfyTextEngine):
    llama_template = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    vision_block = "<|vision_start|><|image_pad|><|vision_end|>"

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer=[2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35], layer_idx=None, special_tokens={"pad": 151643}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=151643)

    def __call__(self, texts: list[str], images: list[torch.Tensor] = ()) -> list[torch.Tensor]:
        def encode(line: str) -> torch.Tensor:
            chunk = self._tokenize_with_weights(line, images)
            cond = self.text_encoder.encode_token_weights(chunk)[0]
            template_end = find_qwen_template_end(chunk[0], cond.shape[2])
            return cond[:, :, template_end:].permute(0, 2, 1, 3).reshape(-1, 12, 2560)

        return self._encode_cached(texts, encode, append=True)

    def _tokenize_with_weights(self, text: str, images: list[torch.Tensor]) -> TOKEN_WEIGHTS:
        llama_text = self.llama_template.format(self.vision_block * len(images) + text.strip())
        tokens = self.tokenizer.tokenize_with_weights(llama_text, disable_weights=True)
        return inject_image_tokens(tokens, images, 151655)
