# https://github.com/Comfy-Org/ComfyUI/blob/v0.36.0/comfy/text_encoders/wan.py

from ._comfy import INF, ComfyTextEngine, SDClipModel, SDTokenizer


class UMT5XXLEngine(ComfyTextEngine):
    supports_emphasis = True

    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder.transformer, layer="last", layer_idx=None, special_tokens={"end": 1, "pad": 0}, enable_attention_masks=True, zero_out_masked=True)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, pad_to_max_length=False, max_length=INF, min_length=512, pad_token=0)
