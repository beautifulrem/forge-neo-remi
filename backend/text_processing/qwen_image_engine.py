# https://github.com/Comfy-Org/ComfyUI/blob/v0.36.0/comfy/text_encoders/qwen_image.py

import torch

from ._comfy import INF, TOKEN_WEIGHTS, ComfyTextEngine, SDClipModel, SDTokenizer, find_qwen_template_end, inject_image_tokens


class Qwen25VL7BEngine(ComfyTextEngine):
    llama_template = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    image_template = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n"
    # Remi: QwenImageEditPlusPipeline's (Edit 2509 / 2511): the "Picture N: <vision>" blocks come with the prompt
    image_plus_template = image_template.replace("<|vision_start|><|image_pad|><|vision_end|>{}", "{}")

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="last", layer_idx=None, special_tokens={"pad": 151643}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=151643)

    def __call__(self, texts: list[str], images: list[torch.Tensor] = (), vision_in_template: bool = True) -> list[torch.Tensor]:
        def encode(line: str) -> torch.Tensor:
            chunk = self._tokenize_with_weights(line, images, vision_in_template)
            cond = self.text_encoder.encode_token_weights(chunk)[0]
            return cond[:, find_qwen_template_end(chunk[0], cond.shape[1]) :]

        return self._encode_cached(texts, encode)

    def _tokenize_with_weights(self, text: str, images: list[torch.Tensor], vision_in_template: bool = True) -> TOKEN_WEIGHTS:
        template = (self.image_template if vision_in_template else self.image_plus_template) if len(images) > 0 else self.llama_template
        tokens = self.tokenizer.tokenize_with_weights(template.format(text), disable_weights=True)
        return inject_image_tokens(tokens, images, 151655)
