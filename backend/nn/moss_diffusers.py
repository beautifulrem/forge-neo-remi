"""HuggingFace Diffusers directory & sharded checkpoint support for MOSS-Image.

Handles:
- complete ``OpenMOSS-Team/MOSS-Image-SFT`` / ``OpenMOSS-Team/MOSS-Image-Base``
  Diffusers directories (``model_index.json`` + sharded ``transformer/`` +
  sharded ``text_encoder/`` + ``vae/``);
- standalone sharded MOSS-Image transformer folders (e.g.
  ``lodestones/MOSS-Image-SFT-8-steps-dmd/transformer``).
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from backend.nn.anima_diffusers import (
    DiffusersDirSpec,
    diffusers_primary_file,
    normalize_qwen_vl_key,
    register_dit_lora_key,
    register_fused_dit_lora_slices,
    register_split_dit_lora_key,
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


# region MOSS-Image & Kromoss LoRA key mapping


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
        if k == "diffusion_model.video_embedder.bias":
            register_dit_lora_key(key_map, "video_embedder.bias", k)
            continue
        if not (k.startswith("diffusion_model.") and k.endswith(".weight")):
            continue
        bare = k[len("diffusion_model.") : -len(".weight")]
        register_dit_lora_key(key_map, bare, k)

        if bare.endswith(".proj.qkv"):
            stem = bare[: -len(".qkv")]
            register_fused_dit_lora_slices(key_map, k, int(sd[k].shape[0]), (f"{stem}.q", f"{stem}.k", f"{stem}.v"))
        elif bare.endswith(".proj.q"):
            prefix = k[: -len(".q.weight")]
            register_split_dit_lora_key(key_map, sd, f"{bare[: -len('.q')]}.qkv", (k, f"{prefix}.k.weight", f"{prefix}.v.weight"))
        elif bare.endswith(".proj.ffn_up_gate"):
            stem = bare[: -len(".ffn_up_gate")]
            register_fused_dit_lora_slices(key_map, k, int(sd[k].shape[0]), (f"{stem}.ffn_up", f"{stem}.ffn_gate"))

    return key_map


# endregion
