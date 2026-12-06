"""HuggingFace Diffusers, Unsloth, VAE, and LoRA support for Qwen-Image-2.1.

Handles:
- complete ``Qwen/Qwen-Image-2.1``, ``Qwen/Qwen-Image-2.1-Turbo``, and
  ``unsloth/Qwen-Image-2.1-Turbo-FP8`` Diffusers directories
  (``model_index.json`` + sharded ``transformer/`` + sharded ``text_encoder/``
  + ``vae/``);
- standalone sharded Qwen-Image-2.1 ``transformer/`` folders;
- exact conversion of Diffusers ``AutoencoderKLQwenImage21`` (238 tensors,
  4-channel RGBA, 4D spatial conv weights) to Forge's native ``Wan22VAE``
  (5D ``CausalConv3d`` weights with ``temporal_kernel=1``);
- bidirectional LoRA key mapping across fused (``img_mlp.gate_up``) and
  unfused (``img_mlp.gate_layer`` + ``img_mlp.proj``) checkpoints for all
  common trainers (ComfyUI, Diffusers, PEFT, ai-toolkit, kohya, LyCORIS,
  OneTrainer).
"""

from __future__ import annotations

import json
import os

import torch

from backend.nn.anima_diffusers import (
    _DIFFUSERS_INDEX_FILES,
    _map_wan_resnet,
    _map_wan_vae_common_key,
    _read_json,
    diffusers_primary_file,
    is_pipeline_diffusers_dir,
    is_sharded_transformer_dir,
    load_diffusers_component_dir,
    load_diffusers_transformer_dir,
    load_diffusers_vae_dir,
    register_dit_lora_key,
)

DIFFUSERS_CLASS = "QwenImage21Transformer2DModel"
DIFFUSERS_PIPELINE_CLASS = "QwenImage21Pipeline"

_CAUSAL_CONV_SUFFIXES = (
    ".conv1.weight",
    ".conv2.weight",
    ".conv_shortcut.weight",
    ".time_conv.weight",
    "quant_conv.weight",
    "post_quant_conv.weight",
    "conv_in.weight",
    "conv_out.weight",
)


# region Diffusers AutoencoderKLQwenImage21 VAE conversion


def is_diffusers_qwen21_vae(state_dict: dict) -> bool:
    """True for Diffusers ``AutoencoderKLQwenImage21`` (4-channel RGBA, 64-latent)
    state dicts (``Qwen/Qwen-Image-2.1/vae`` and ``unsloth/Qwen-Image-2.1-*/vae``).

    Distinguished from Wan 2.1 ``AutoencoderKLWan`` by nested
    ``encoder.down_blocks.0.resnets.*`` / singular ``upsampler.*`` containers.
    """

    if not ("decoder.mid_block.resnets.0.norm1.gamma" in state_dict and "decoder.norm_out.gamma" in state_dict):
        return False
    return (
        "encoder.down_blocks.0.resnets.0.conv1.weight" in state_dict
        or "decoder.up_blocks.0.upsampler.resample.1.weight" in state_dict
    )


def _maybe_unsqueeze_causal_conv(raw_key: str, value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 4 and raw_key.endswith(_CAUSAL_CONV_SUFFIXES):
        return value.unsqueeze(2)
    return value


_QWEN21_SIDE_SPEC = {
    "encoder": ("down_blocks.", "downsamples", "downsampler", 2),
    "decoder": ("up_blocks.", "upsamples", "upsampler", 3),
}


def convert_diffusers_qwen21_vae(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert Diffusers ``AutoencoderKLQwenImage21`` keys (238 tensors) into
    Forge's native ``Wan22VAE`` layout (bit-exact)."""

    # Count resnet blocks per stage so the trailing downsampler / upsampler
    # lands at the exact Sequential slot regardless of num_res_blocks.
    resnets_by_side: dict[str, dict[int, int]] = {"encoder": {}, "decoder": {}}
    for key in state_dict:
        if ".resnets." not in key:
            continue
        parts = key.split(".")
        if len(parts) >= 5 and parts[0] in _QWEN21_SIDE_SPEC and parts[1] == _QWEN21_SIDE_SPEC[parts[0]][0][:-1] and parts[2].isdigit() and parts[4].isdigit():
            counts = resnets_by_side[parts[0]]
            stage, r_idx = int(parts[2]), int(parts[4])
            counts[stage] = max(counts.get(stage, 0), r_idx + 1)

    out: dict[str, torch.Tensor] = {}
    for key, raw_value in state_dict.items():
        value = _maybe_unsqueeze_causal_conv(key, raw_value)
        new_key = _map_wan_vae_common_key(key)
        if new_key is None:
            new_key = key
            side, _, rest = key.partition(".")
            spec = _QWEN21_SIDE_SPEC.get(side)
            if spec is not None and rest.startswith(spec[0]):
                _blk_prefix, target_attr, sampler_kind, default_slot = spec
                parts = rest.split(".", 3)
                if len(parts) == 4 and parts[1].isdigit():
                    stage = int(parts[1])
                    kind, tail = parts[2], parts[3]
                    if kind == "resnets" and "." in tail:
                        r_idx, sub = tail.split(".", 1)
                        if r_idx.isdigit():
                            new_key = f"{side}.{target_attr}.{stage}.{target_attr}.{r_idx}.{_map_wan_resnet(sub)}"
                    elif kind == sampler_kind:
                        slot = resnets_by_side[side].get(stage, default_slot)
                        new_key = f"{side}.{target_attr}.{stage}.{target_attr}.{slot}.{tail}"

        out[new_key] = value
    return out


# endregion


# region Diffusers & sharded directories

qwen21_diffusers_primary_file = diffusers_primary_file


def is_qwen21_diffusers_dir(path: os.PathLike | str) -> bool:
    """True for a local Diffusers pipeline folder for Qwen-Image-2.1 (Base or Turbo)."""

    return is_pipeline_diffusers_dir(path, class_tokens=(DIFFUSERS_PIPELINE_CLASS,), transformer_class=DIFFUSERS_CLASS)


def is_sharded_qwen21_transformer_dir(path: os.PathLike | str) -> bool:
    """True for a standalone (sharded) Qwen-Image-2.1 transformer folder."""

    return is_sharded_transformer_dir(
        path,
        transformer_class=DIFFUSERS_CLASS,
        weight_map_pred=lambda wm: "txt_in.text_norm.weight" in wm
        and "modulation.1.weight" in wm
        and ("transformer_blocks.0.img_mlp.proj.weight" in wm or "transformer_blocks.0.img_mlp.gate_up.weight" in wm),
    )


def is_qwen21_checkpoint_dir(path: os.PathLike | str) -> bool:
    return is_qwen21_diffusers_dir(path) or is_sharded_qwen21_transformer_dir(path)


def load_qwen21_diffusers_dir(directory: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """Load a ``Qwen/Qwen-Image-2.1*`` / ``unsloth/Qwen-Image-2.1*`` Diffusers
    folder or standalone sharded transformer folder into Forge's unified
    checkpoint state dict."""

    from backend.nn.krea_diffusers import normalize_qwen3vl_key

    root = os.fspath(directory)
    raw, metadata, is_pipeline, _dir = load_diffusers_transformer_dir(root, "Qwen-Image-2.1")
    sd: dict[str, torch.Tensor] = {
        (k if k.startswith("model.diffusion_model.") else f"model.diffusion_model.{k}"): v
        for k, v in raw.items()
    }
    del raw

    if not is_pipeline:
        return sd, metadata

    metadata = dict(metadata or {})
    for index_name in _DIFFUSERS_INDEX_FILES:
        index = _read_json(os.path.join(root, index_name))
        if index and isinstance(index.get("sample_sigmas"), list) and index["sample_sigmas"]:
            metadata["qwen21_sample_sigmas"] = json.dumps(index["sample_sigmas"])
            break

    sched_cfg = _read_json(os.path.join(root, "scheduler", "scheduler_config.json"))
    if sched_cfg and "use_dynamic_shifting" in sched_cfg:
        metadata["qwen21_dynamic_shifting"] = str(bool(sched_cfg["use_dynamic_shifting"])).lower()

    load_diffusers_component_dir(root, "text_encoder", "text_encoders.qwen3vl_8b.transformer.", sd, normalize=normalize_qwen3vl_key)
    load_diffusers_vae_dir(root, sd, convert=lambda v: convert_diffusers_qwen21_vae(v) if is_diffusers_qwen21_vae(v) else v)

    return sd, metadata


# endregion


# region LoRA key mapping


def qwen21_lora_key_map(sd: dict[str, torch.Tensor]) -> dict[str, object]:
    """Map Qwen-Image-2.1 LoRA keys from every common trainer (ComfyUI,
    Diffusers, PEFT, ai-toolkit, kohya, LyCORIS, OneTrainer) onto the loaded
    ``diffusion_model.*`` weights — bidirectionally bridging fused
    ``img_mlp.gate_up`` and unfused ``img_mlp.gate_layer`` + ``img_mlp.proj``."""

    from modules_forge.packages.comfy.lora import SplitTargets

    key_map: dict[str, object] = {}

    for k in sd:
        if not (k.startswith("diffusion_model.") and k.endswith(".weight")):
            continue
        bare = k[len("diffusion_model.") : -len(".weight")]
        register_dit_lora_key(key_map, bare, k)

        if bare.endswith(".img_mlp.gate_up"):
            # Fused checkpoint: accept both fused ``gate_up`` LoRAs (registered
            # above) and unfused Diffusers ``gate_layer`` / ``proj`` LoRAs.
            half = int(sd[k].shape[0]) // 2
            stem = bare[: -len(".gate_up")]
            register_dit_lora_key(key_map, f"{stem}.gate_layer", (k, (0, 0, half)))
            register_dit_lora_key(key_map, f"{stem}.proj", (k, (0, half, half)))
        elif bare.endswith(".img_mlp.gate_layer"):
            # Unfused Diffusers / Unsloth checkpoint: accept fused ComfyUI /
            # ai-toolkit ``img_mlp.gate_up`` LoRAs via SplitTargets.
            proj_key = k[: -len(".gate_layer.weight")] + ".proj.weight"
            if proj_key in sd:
                g_dim = int(sd[k].shape[0])
                p_dim = int(sd[proj_key].shape[0])
                stem = bare[: -len(".gate_layer")]
                register_dit_lora_key(
                    key_map,
                    f"{stem}.gate_up",
                    SplitTargets(
                        targets=((k, 0, g_dim), (proj_key, g_dim, p_dim)),
                        slice_dim=0,
                        full_dim=g_dim + p_dim,
                    ),
                )

    return key_map


# endregion
