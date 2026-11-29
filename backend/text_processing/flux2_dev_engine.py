# Remi: FLUX.2 [dev] text features from Mistral Small 3.x
# features: diffusers Flux2Pipeline._get_mistral_3_small_prompt_embeds (hidden_states 10 / 20 / 30, layer-major per token)
# token window: ComfyUI comfy/text_encoders/flux.py Flux2Tokenizer (no padding to 512: the reference
# pads on the left to 512, and the states it computes at those fully masked positions depend on the
# attention kernel; the real-token states do not depend on the padding)

import torch

from backend.args import dynamic_args
from backend.nn.llm.mistral3_small import HIDDEN_LAYERS
from backend.text_processing import emphasis

from ._comfy import EMBEDDINGS, INF, SDClipModel, SDTokenizer
from .ernie_engine import Wrap

SYSTEM_MESSAGE = """You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object
attribution and actions without speculation."""
"""diffusers ``pipelines/flux2/system_messages.py`` ``SYSTEM_MESSAGE`` (from black-forest-labs/flux2)."""

TEMPLATE = "[SYSTEM_PROMPT]" + SYSTEM_MESSAGE + "[/SYSTEM_PROMPT][INST]{}[/INST]"
"""The tokenizer's chat template for ``[system, user]`` without a generation prompt, BOS left to the tokenizer."""

BOS_TOKEN = 1
PAD_TOKEN = 11


class Mistral3SmallEngine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer=list(HIDDEN_LAYERS), layer_idx=None, special_tokens={"start": BOS_TOKEN, "pad": PAD_TOKEN}, layer_norm_hidden_state=False, enable_attention_masks=True, return_attention_masks=True)
        self.tokenizer = SDTokenizer(Wrap(tokenizer), pad_with_end=False, has_end_token=False, pad_to_max_length=False, pad_token=PAD_TOKEN, start_token=BOS_TOKEN, max_length=INF, min_length=1, pad_left=True, disable_weights=True)

    @property
    def emphasis(self) -> "emphasis.Emphasis":
        return emphasis.EmphasisNone()

    def tokenize(self, texts: str | list[str]) -> EMBEDDINGS | list[EMBEDDINGS]:
        if isinstance(texts, str):
            return self.tokenizer.tokenizer(TEMPLATE.format(texts))["input_ids"]
        return [self.tokenizer.tokenizer(TEMPLATE.format(t))["input_ids"] for t in texts]

    def __call__(self, texts: list[str]) -> list[torch.Tensor]:
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"

        zs: list[torch.Tensor] = []
        cache: dict[str, torch.Tensor] = {}

        for line in texts:
            line = TEMPLATE.format(line.replace("[IMG]", ""))  # as the reference: no image tokens in a text-only prompt

            if line in cache:
                cond = cache[line]
            else:
                chunk = self.tokenizer.tokenize_with_weights(line, disable_weights=True)
                cond = self.text_encoder.encode_token_weights(chunk)[0]  # (1, layers, tokens, 5120)
                cond = cond.movedim(1, 2)
                cond = cond.reshape(cond.shape[0], cond.shape[1], -1)  # (1, tokens, layers * 5120)
                cache[line] = cond

            zs.extend(cond)

        return zs
