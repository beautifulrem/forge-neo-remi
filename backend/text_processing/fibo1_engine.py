"""Bria FIBO (v1) text conditioning: SmolLM3-3B's hidden states, as ``BriaFiboPipeline`` takes them.

- the prompt (a VGL JSON caption, or any text) is tokenized as written: no chat template, no
  BOS, at most 3000 tokens; an empty prompt (and an empty negative) is the BOS token alone;
- every hidden state is kept: the embeddings, the 35 layer outputs that feed the next layer and
  the normed last one (37 x 2048), side by side as one (tokens, 75776) context. The DiT takes
  its text stream from the last two and gives each of its 46 blocks one of them.
"""

from __future__ import annotations

import torch

from backend.args import dynamic_args
from backend.text_processing import emphasis

from ._comfy import SDClipModel, SDTokenizer

BOS = 128000  # <|begin_of_text|>
PAD = 128004  # <|finetune_right_pad_id|>
MAX_TOKENS = 3000  # the pipeline's max_sequence_length


class Fibo1TextEngine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = SDClipModel(text_encoder, layer="all", layer_idx=None, special_tokens={"pad": PAD}, layer_norm_hidden_state=False)
        self.tokenizer = SDTokenizer(tokenizer, pad_with_end=False, has_start_token=False, has_end_token=False, pad_to_max_length=False, max_length=MAX_TOKENS, min_length=1, pad_token=PAD)

    @property
    def emphasis(self) -> "emphasis.Emphasis":
        return emphasis.EmphasisNone()

    def tokenize(self, texts: str | list[str]) -> list[int] | list[list[int]]:
        if isinstance(texts, str):
            return self.token_ids(texts)
        return [self.token_ids(t) for t in texts]

    def token_ids(self, text: str) -> list[int]:
        if text == "":
            return [BOS]
        return self.tokenizer.tokenizer(text, add_special_tokens=True, truncation=True, max_length=MAX_TOKENS)["input_ids"]

    def encode(self, text: str) -> torch.Tensor:
        """The (tokens, 37 * 2048) context of one prompt."""
        out = self.text_encoder.encode_token_weights([[(token, 1.0) for token in self.token_ids(text)]])[0]  # (1, 37, tokens, 2048)
        return out[0].to(torch.bfloat16).permute(1, 0, 2).flatten(1)

    def __call__(self, texts: list[str]) -> list[torch.Tensor]:
        if any(emphasis.uses_emphasis(text) for text in texts):
            dynamic_args.last_extra_generation_params["Emphasis"] = "None"
        cache: dict[str, torch.Tensor] = {}
        return [cache[line] if line in cache else cache.setdefault(line, self.encode(line)) for line in texts]
