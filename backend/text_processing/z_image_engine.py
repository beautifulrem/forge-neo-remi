# https://github.com/Comfy-Org/ComfyUI/blob/v0.36.0/comfy/text_encoders/z_image.py

import torch

from backend.args import dynamic_args

from ._comfy import INF, ComfyTextEngine, SDClipModel, SDTokenizer


class Qwen34BEngine(ComfyTextEngine):
    llama_template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="hidden", layer_idx=-2, special_tokens={"pad": 151643}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=INF, min_length=1, pad_token=151643)

    def _encode_text(self, text: str) -> torch.Tensor:
        """One string, encoded on its own: ``(tokens, dim)``."""

        chunk = self.tokenizer.tokenize_with_weights(text, disable_weights=True)
        return self.text_encoder.encode_token_weights(chunk)[0][0]

    def encode_omni(self, texts: list[str], num_refs: int) -> list[torch.Tensor]:
        """Z-Image-Omni prompts: each prompt's ``num_refs + 2`` segments (:func:`omni_prompt_segments`) encoded
        separately, as ``ZImageOmniPipeline`` does, then concatenated; the lengths of the prompt-independent
        segments go to ``dynamic_args.zimage_segments`` so the model can split them again."""

        self._note_emphasis(texts)
        cache: dict[str, torch.Tensor] = {}

        def encode(text: str) -> torch.Tensor:
            if text not in cache:
                cache[text] = self._encode_text(text)
            return cache[text]

        zs = [torch.cat([encode(segment) for segment in omni_prompt_segments(line, num_refs)], dim=0) for line in texts]
        head, *_, tail = omni_prompt_segments("", num_refs)
        dynamic_args.zimage_segments = (encode(head).shape[0], encode(OMNI_BETWEEN_IMAGES).shape[0], encode(tail).shape[0])
        return zs


OMNI_BETWEEN_IMAGES = "<|vision_end|><|vision_start|>"


def omni_prompt_segments(prompt: str, num_refs: int) -> list[str]:
    """Caption segments around ``num_refs`` reference images (``ZImageOmniPipeline._encode_prompt``)."""

    if num_refs < 1:
        return ["<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"]
    return [
        "<|im_start|>user\n<|vision_start|>",
        *[OMNI_BETWEEN_IMAGES] * (num_refs - 1),
        "<|vision_end|>" + prompt + "<|im_end|>\n<|im_start|>assistant\n<|vision_start|>",
        "<|vision_end|><|im_end|>",
    ]
