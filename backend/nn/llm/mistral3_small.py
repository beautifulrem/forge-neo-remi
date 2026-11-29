"""Mistral Small 3.x (24B) as the FLUX.2 [dev] text encoder (Remi).

FLUX.2 [dev] reads the hidden states the Hugging Face model reports as
``hidden_states[10]``, ``[20]`` and ``[30]`` (the inputs of decoder layers 10,
20 and 30) and concatenates them per token into 3 x 5120 = 15360 features
(diffusers ``Flux2Pipeline._get_mistral_3_small_prompt_embeds``). Nothing past
layer 29 is ever used, so the encoder is built with 30 layers and no final norm:
``Llama2_`` then returns the output of layer 29 un-normed as the third state,
which is exactly ``hidden_states[30]``. Comfy-Org's repacks already ship only
those 30 layers; the 40-layer Diffusers / BFL weights are trimmed on intake by
``normalize_mistral3_small_key``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import torch.nn as nn

from backend.nn.llm.llama import BaseLlama, Llama2_

HIDDEN_LAYERS: tuple[int, ...] = (10, 20, 30)
"""Indices into the Hugging Face ``hidden_states`` tuple FLUX.2 [dev] stacks."""

USED_LAYERS = max(HIDDEN_LAYERS)
"""Decoder layers the features need (layers 0..29)."""


@dataclass
class Mistral3Small24BConfig:
    vocab_size: int = 131072
    hidden_size: int = 5120
    intermediate_size: int = 32768
    num_hidden_layers: int = USED_LAYERS
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1000000000.0
    transformer_type: str = "llama"
    head_dim: int = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None
    q_norm = None
    k_norm = None
    rope_scale = None
    final_norm: bool = False


_CHECKED_KEYS = ("vocab_size", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "rms_norm_eps", "rope_theta", "head_dim")


class Mistral3Small24B(BaseLlama, nn.Module):
    """The language model of ``Mistral3ForConditionalGeneration``, layers 0..29 only."""

    def __init__(self, config_dict: dict | None = None, *, config: Mistral3Small24BConfig | None = None):
        super().__init__()
        config = config or Mistral3Small24BConfig()
        text_config = (config_dict or {}).get("text_config", config_dict or {})
        expected = asdict(config)
        for key in _CHECKED_KEYS:
            if key in text_config and key in expected:
                assert float(text_config[key]) == float(expected[key]), f"Mistral Small 3 text encoder: {key}={text_config[key]}, expected {expected[key]}"
        assert config.num_hidden_layers >= USED_LAYERS and not config.final_norm, "FLUX.2 [dev] reads layer 30 before any final norm"

        self.num_layers = config.num_hidden_layers
        self.model = Llama2_(config)


_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def normalize_mistral3_small_key(key: str) -> str | None:
    """Map a Mistral Small 3.x checkpoint key onto ``Mistral3Small24B``'s ``model.*``
    names, or ``None`` for weights FLUX.2 [dev] never reads (vision tower, projector,
    LM head, the final norm, layers 30+, Comfy's ``tekken_model`` / ``scaled_fp8``).

    Handles Comfy-Org repacks (``model.*``), Diffusers / transformers < 4.52
    (``language_model.model.*``) and transformers >= 4.52 (``model.language_model.*``).
    """

    for prefix in ("language_model.model.", "model.language_model."):
        if key.startswith(prefix):
            key = "model." + key[len(prefix) :]
            break
    if not key.startswith(("model.embed_tokens.", "model.layers.")):
        return None
    if (m := _LAYER_RE.match(key)) and int(m.group(1)) >= USED_LAYERS:
        return None
    return key


def is_mistral3_small_state_dict(sd) -> bool:
    """True for a Mistral Small 3.x text encoder (5120 wide, no Qwen3 q/k norms) in any key layout."""

    for prefix in ("model.", "language_model.model.", "model.language_model."):
        w = sd.get(f"{prefix}layers.0.post_attention_layernorm.weight")
        if w is not None and f"{prefix}layers.0.self_attn.q_norm.weight" not in sd:
            return int(w.shape[0]) == 5120
    return False
