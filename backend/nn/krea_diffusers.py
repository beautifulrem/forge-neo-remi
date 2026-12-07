"""HuggingFace Diffusers & Unsloth format support for Krea 2.

Handles:
- complete ``krea/Krea-2-Raw``, ``krea/Krea-2-Turbo``, and ``unsloth/Krea-2-Turbo``
  Diffusers directories (``model_index.json`` + sharded ``transformer/`` +
  ``text_encoder/`` + ``vae/``);
- standalone sharded Krea 2 Diffusers ``transformer/`` directories;
- standalone Diffusers-keyed checkpoints (including ``unsloth/Krea-2-Turbo-FP8``'s
  ``Krea-2-Turbo-FP8.safetensors`` and ``Krea-2-Turbo-INT8.safetensors`` after
  TorchAO ``_weight_qdata`` conversion);
- ``Qwen3VL`` text encoder key normalization (``language_model.*`` / ``visual.*``).
"""

from __future__ import annotations

import os

import torch

from backend.nn.anima_diffusers import (
    _DIFFUSERS_INDEX_FILES,
    DiffusersDirSpec,
    _read_json,
    diffusers_primary_file,
    maybe_convert_wan_vae,
    normalize_qwen_vl_key,
    register_dit_lora_key,
)
from backend.nn.anima_diffusers import strip_diffusers_prefix as _strip_diffusers_prefix

_BLOCK_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("attn.to_q.", "attn.wq."),
    ("attn.to_k.", "attn.wk."),
    ("attn.to_v.", "attn.wv."),
    ("attn.to_gate.", "attn.gate."),
    ("attn.to_out.0.", "attn.wo."),
    ("attn.to_out.", "attn.wo."),
    ("attn.norm_q.weight", "attn.qknorm.qnorm.scale"),
    ("attn.norm_k.weight", "attn.qknorm.knorm.scale"),
    ("ff.gate.", "mlp.gate."),
    ("ff.up.", "mlp.up."),
    ("ff.down.", "mlp.down."),
    ("norm1.weight", "prenorm.scale"),
    ("norm2.weight", "postnorm.scale"),
)

_TOP_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("img_in.", "first."),
    ("time_embed.linear_1.", "tmlp.0."),
    ("time_embed.linear_2.", "tmlp.2."),
    ("time_mod_proj.", "tproj.1."),
    ("txt_in.norm.weight", "txtmlp.0.scale"),
    ("txt_in.linear_1.", "txtmlp.1."),
    ("txt_in.linear_2.", "txtmlp.3."),
    ("text_fusion.projector.", "txtfusion.projector."),
    ("final_layer.norm.weight", "last.norm.scale"),
    ("final_layer.scale_shift_table", "last.modulation.lin"),
    ("final_layer.linear.", "last.linear."),
)


def is_diffusers_krea2_transformer(state_dict: dict) -> bool:
    """True for Diffusers ``Krea2Transformer2DModel`` state dicts (including
    Unsloth FP8/INT8 checkpoints converted via ``convert_quantization``)."""

    has_projector = any(
        _strip_diffusers_prefix(k) == "text_fusion.projector.weight"
        for k in state_dict
    )
    if not has_projector:
        return False
    return any(
        _strip_diffusers_prefix(k).startswith(
            ("transformer_blocks.0.attn.to_q.", "transformer_blocks.0.scale_shift_table")
        )
        for k in state_dict
    )


def _map_block_rest(rest: str) -> str:
    for src, dst in _BLOCK_KEY_MAP:
        if src.endswith("."):
            if rest.startswith(src):
                return f"{dst}{rest[len(src) :]}"
        elif rest == src:
            return dst
    return rest


def convert_diffusers_krea2_transformer(
    state_dict: dict[str, torch.Tensor],
    output_prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Convert Diffusers ``Krea2Transformer2DModel`` keys (plus any quantized
    sidecar tensors such as ``.weight_scale`` and ``.comfy_quant``) into Forge's
    native ``SingleStreamDiT`` state dict layout (bit-exact)."""

    out: dict[str, torch.Tensor] = {}
    for raw_key, value in state_dict.items():
        key = _strip_diffusers_prefix(raw_key)
        mapped: str | None = None

        if key.startswith("transformer_blocks."):
            parts = key.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit():
                idx, rest = parts[1], parts[2]
                if rest == "scale_shift_table":
                    mapped = f"blocks.{idx}.mod.lin"
                    if value.ndim == 2:
                        value = value.reshape(-1)
                else:
                    mapped = f"blocks.{idx}.{_map_block_rest(rest)}"
        elif key.startswith(("text_fusion.layerwise_blocks.", "text_fusion.refiner_blocks.")):
            parts = key.split(".", 3)
            if len(parts) == 4 and parts[2].isdigit():
                sub, idx, rest = parts[1], parts[2], parts[3]
                mapped = f"txtfusion.{sub}.{idx}.{_map_block_rest(rest)}"
        else:
            for src, dst in _TOP_KEY_MAP:
                if src.endswith("."):
                    if key.startswith(src):
                        mapped = f"{dst}{key[len(src) :]}"
                        break
                elif key == src:
                    mapped = dst
                    break

        out[f"{output_prefix}{mapped or key}"] = value
    return out


normalize_qwen3vl_key = normalize_qwen_vl_key
krea2_diffusers_primary_file = diffusers_primary_file


def _krea2_post_pipeline(root: str, _sd: dict[str, torch.Tensor], metadata: dict) -> None:
    for index_name in _DIFFUSERS_INDEX_FILES:
        index = _read_json(os.path.join(root, index_name))
        if index and "is_distilled" in index:
            metadata["krea2_is_distilled"] = str(bool(index["is_distilled"])).lower()
            break


_DIR_SPEC = DiffusersDirSpec(
    label="Krea 2",
    class_tokens=("Krea2",),
    transformer_classes=("Krea2Transformer2DModel",),
    sharded_transformer_classes=(),
    weight_map_pred=lambda wm: ("text_fusion.projector.weight" in wm and "transformer_blocks.0.scale_shift_table" in wm)
    or ("txtfusion.projector.weight" in wm and "blocks.0.mod.lin" in wm),
    convert_transformer=lambda raw: convert_diffusers_krea2_transformer(raw) if is_diffusers_krea2_transformer(raw) else raw,
    components=(("text_encoder", "text_encoders.qwen3vl_4b.transformer.", normalize_qwen3vl_key),),
    vae_kwargs={"convert": maybe_convert_wan_vae},
    post_pipeline=_krea2_post_pipeline,
)

is_krea2_diffusers_dir = _DIR_SPEC.is_pipeline
is_sharded_krea2_transformer_dir = _DIR_SPEC.is_sharded
load_krea2_diffusers_dir = _DIR_SPEC.load

_LORA_BLOCK_ALIASES: dict[str, tuple[str, ...]] = {
    "attn.wq": ("attn.to_q",),
    "attn.wk": ("attn.to_k",),
    "attn.wv": ("attn.to_v",),
    "attn.gate": ("attn.to_gate",),
    "attn.wo": ("attn.to_out.0", "attn.to_out"),
    "mlp.gate": ("ff.gate",),
    "mlp.up": ("ff.up",),
    "mlp.down": ("ff.down",),
}
_LORA_TOP_ALIASES: dict[str, str] = {
    "first": "img_in",
    "tmlp.0": "time_embed.linear_1",
    "tmlp.2": "time_embed.linear_2",
    "tproj.1": "time_mod_proj",
    "txtmlp.1": "txt_in.linear_1",
    "txtmlp.3": "txt_in.linear_2",
    "txtfusion.projector": "text_fusion.projector",
    "last.linear": "final_layer.linear",
}


def krea2_lora_key_map(sd: dict[str, torch.Tensor]) -> dict[str, object]:
    """LoRA key map for Krea 2 across native, Diffusers, PEFT, kohya, LyCORIS, and OneTrainer."""

    key_map: dict[str, object] = {}
    for k in sd:
        if not k.startswith("diffusion_model."):
            continue
        if not k.endswith(".weight"):
            bare = k[len("diffusion_model.") :]
            for prefix in ("", "transformer.", "base_model.model.", "base_model.model.diffusion_model."):
                key_map[f"{prefix}{bare}"] = k
            continue
        bare = k[len("diffusion_model.") : -len(".weight")]
        register_dit_lora_key(key_map, bare, k)
        if bare in _LORA_TOP_ALIASES:
            register_dit_lora_key(key_map, _LORA_TOP_ALIASES[bare], k)
        elif bare.startswith(("blocks.", "txtfusion.layerwise_blocks.", "txtfusion.refiner_blocks.")):
            is_main = bare.startswith("blocks.")
            parts = bare.split(".", 2 if is_main else 3)
            rest = parts[-1]
            if rest in _LORA_BLOCK_ALIASES:
                dst_prefix = f"transformer_blocks.{parts[1]}" if is_main else f"text_fusion.{parts[1]}.{parts[2]}"
                for alias in _LORA_BLOCK_ALIASES[rest]:
                    register_dit_lora_key(key_map, f"{dst_prefix}.{alias}", k)
    return key_map
