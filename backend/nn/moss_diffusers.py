"""HuggingFace Diffusers directory & sharded checkpoint support for MOSS-Image.

Handles:
- complete ``OpenMOSS-Team/MOSS-Image-SFT`` / ``OpenMOSS-Team/MOSS-Image-Base``
  Diffusers directories (``model_index.json`` + sharded ``transformer/`` +
  sharded ``text_encoder/`` + ``vae/``);
- standalone sharded MOSS-Image transformer folders (e.g.
  ``lodestones/MOSS-Image-SFT-8-steps-dmd/transformer``);
- unified checkpoint-directory discovery shared by ``modules.sd_models`` for
  both Anima and MOSS-Image Diffusers folders.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import torch

from backend.nn.anima_diffusers import (
    DiffusersDirSpec,
    diffusers_primary_file,
    normalize_qwen_vl_key,
    register_dit_lora_key,
    register_split_dit_lora_key,
)
from backend.nn.dit_registry import (  # noqa: F401 -- backward-compat re-export
    diffusers_checkpoint_info,
    is_diffusers_checkpoint_dir,
)

moss_diffusers_primary_file = diffusers_primary_file
normalize_qwen35_9b_key = normalize_qwen_vl_key

_DIR_SPEC = DiffusersDirSpec(
    label="MOSS-Image",
    class_tokens=("MOSSImage",),
    transformer_classes=("MOSSImageTransformer",),
    sharded_transformer_classes=(),
    weight_map_pred=lambda wm: any(k.endswith("shared_block_modulation.weight") for k in wm) and any(k.endswith("layers.0.proj.ffn_up_gate.weight") for k in wm),
    components=(("text_encoder", "text_encoders.qwen35_9b.transformer.", normalize_qwen35_9b_key),),
    vae_kwargs={"unwrap_quant_conv": True},
)

is_moss_diffusers_dir = _DIR_SPEC.is_pipeline
is_sharded_moss_transformer_dir = _DIR_SPEC.is_sharded
load_moss_diffusers_dir = _DIR_SPEC.load


# region Kromoss & 8-step DMD/DMD2 detection and LoRA key mapping

_KROMOSS_RE = re.compile(r"(?:^|[-_ /])(?:kromoss|moss[-_ ]?image[-_ ]?sft[-_ ]?8[-_ ]?steps?[-_ ]?dmd2?)(?:$|[-_ /.])", re.IGNORECASE)
_DMD2_RE = re.compile(r"(?:^|[-_ /])(?:dmd2?|8[-_]?steps?[-_ ]?dmd2?|turbo)(?:$|[-_ /.])", re.IGNORECASE)


def is_kromoss_variant(name: str = "", metadata: Mapping | None = None) -> bool:
    """True when a checkpoint name or safetensors metadata identifies a
    ``lodestones/Kromoss`` or 8-step MOSS-Image DMD/DMD2 variant."""

    if name and _KROMOSS_RE.search(name):
        return True
    if metadata:
        joined = " ".join(str(v) for v in metadata.values() if isinstance(v, (str, int, float)))
        if joined and _KROMOSS_RE.search(joined):
            return True
    return False


def is_dmd2_lora(name: str = "", state_dict: Mapping | None = None) -> bool:
    """True when a LoRA filename or state dict matches an 8-step MOSS/Kromoss
    DMD/DMD2 distillation adapter."""

    if name and _DMD2_RE.search(name):
        if state_dict is None:
            return True
        # Confirm MOSS-Image layer structure if tensors are supplied
        if any(".proj." in k or "shared_block_modulation" in k for k in state_dict):
            return True
    return False


def moss_lora_key_map(sd: Mapping[str, torch.Tensor]) -> dict[str, object]:
    """Comprehensive bidirectional LoRA/LoKr key map for MOSS-Image & Kromoss
    (including 8-step DMD/DMD2 LoRAs from ComfyUI, Diffusers, PEFT, ai-toolkit,
    kohya, LyCORIS, and OneTrainer).

    Bidirectionally bridges:
    - fused ``layers.{i}.proj.qkv`` <-> split ``layers.{i}.proj.{q,k,v}``;
    - fused ``layers.{i}.proj.ffn_up_gate`` <-> split ``ffn_up`` / ``ffn_gate``
      (emitted by some DMD2 / Diffusers trainers).
    """

    key_map: dict[str, object] = {}

    for k in sd:
        if not (k.startswith("diffusion_model.") and k.endswith(".weight")):
            continue
        bare = k[len("diffusion_model.") : -len(".weight")]
        register_dit_lora_key(key_map, bare, k)

        if bare.endswith(".proj.qkv"):
            third = int(sd[k].shape[0]) // 3
            stem = bare[: -len(".qkv")]
            for i, proj in enumerate(("q", "k", "v")):
                register_dit_lora_key(key_map, f"{stem}.{proj}", (k, (0, i * third, third)))
        elif bare.endswith(".proj.q"):
            prefix = k[: -len(".q.weight")]
            register_split_dit_lora_key(key_map, sd, f"{bare[: -len('.q')]}.qkv", (k, f"{prefix}.k.weight", f"{prefix}.v.weight"))
        elif bare.endswith(".proj.ffn_up_gate"):
            half = int(sd[k].shape[0]) // 2
            stem = bare[: -len(".ffn_up_gate")]
            register_dit_lora_key(key_map, f"{stem}.ffn_up", (k, (0, 0, half)))
            register_dit_lora_key(key_map, f"{stem}.ffn_gate", (k, (0, half, half)))

    return key_map


# endregion
