"""HuggingFace Diffusers, Unsloth FP8/INT8-ConvRot, LoRA & Spectrum helpers for Z-Image.

Covers the full Z-Image family (6B Apache-2.0):
- ``Tongyi-MAI/Z-Image`` (Base), ``Tongyi-MAI/Z-Image-Turbo`` (8-step distilled),
  ``Tongyi-MAI/Z-Image-Omni`` / ``Z-Image-Edit`` (reference conditioning);
- ``unsloth/Z-Image-Turbo-FP8`` and ``unsloth/Z-Image-Turbo-INT8-ConvRot``
  Diffusers / TorchAO checkpoints;
- Single-file Diffusers ``ZImageTransformer2DModel`` conversion into Forge's
  native ``NextDiT`` layout (preserving quantized sidecars ``.weight_scale`` /
  ``.comfy_quant``);
- Bidirectional LoRA key mapping across fused ``attention.qkv`` and split
  ``attention.to_q`` / ``to_k`` / ``to_v`` (plus ``all_x_embedder.2-1`` /
  ``all_final_layer.2-1`` and every common trainer prefix);
- Spectrum pre-head fast-forward & non-blocking workflow advice.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import torch

from backend.nn.anima_diffusers import (
    _SHARD_INDEX_FILES,
    DiffusersDirSpec,
    _read_json,
    diffusers_primary_file,
    register_dit_lora_key,
    register_fused_dit_lora_slices,
    register_split_dit_lora_key,
)
from backend.nn.anima_diffusers import strip_diffusers_prefix as _strip_prefix

DIFFUSERS_CLASS = "ZImageTransformer2DModel"
DIFFUSERS_PIPELINE_CLASSES = ("ZImagePipeline", "ZImageTurboPipeline", "ZImageOmniPipeline", "ZImageEditPipeline")


def is_zimage_state_dict(state_dict: Mapping[str, torch.Tensor]) -> bool:
    """True when ``state_dict`` matches a Z-Image ``NextDiT`` checkpoint (native
    or Diffusers keys, distinguished from Lumina2 by ``z_image_modulation``
    256-dim AdaLN or 3840 hidden dim)."""

    keys = {_strip_prefix(k): v for k, v in state_dict.items()}
    if any(k.startswith("clip_text_pooled_proj.") for k in keys):
        return False
    if "cap_pad_token" not in keys and "x_pad_token" not in keys:
        return False
    has_nextdit = (
        ("cap_embedder.1.weight" in keys or "cap_embedder.0.weight" in keys)
        and ("noise_refiner.0.attention.qkv.weight" in keys or "noise_refiner.0.attention.to_q.weight" in keys or "layers.0.attention.qkv.weight" in keys or "layers.0.attention.to_q.weight" in keys)
    )
    if not has_nextdit:
        return False
    # Z-Image uses 256-dim adaLN_modulation.0 (vs Lumina2's Sequential(SiLU, Linear(1024, ...)) at .1)
    if "layers.0.adaLN_modulation.0.weight" in keys or "all_x_embedder.2-1.weight" in keys:
        return True
    cap_w = keys.get("cap_embedder.1.weight")
    return isinstance(cap_w, torch.Tensor) and cap_w.ndim == 2 and int(cap_w.shape[0]) == 3840


def is_diffusers_zimage_transformer(state_dict: Mapping[str, torch.Tensor]) -> bool:
    """True for Diffusers ``ZImageTransformer2DModel`` single-file state dicts."""

    keys = {_strip_prefix(k) for k in state_dict}
    if "perceiver.latent_queries" in keys:  # Bria Fibo 2.0 reuses Z-Image's block names
        return False
    has_split_attn = (
        any(k.startswith("layers.0.attention.to_q.") for k in keys)
        or any(k.startswith("noise_refiner.0.attention.to_q.") for k in keys)
        or "noise_refiner.0.attention.norm_k.weight" in keys
    )
    has_diffusers_embed = "all_x_embedder.2-1.weight" in keys or "all_final_layer.2-1.linear.weight" in keys
    return has_split_attn or has_diffusers_embed


def normalize_zimage_attention_keys(
    raw: Mapping[str, torch.Tensor],
    *,
    prefix_rewrites: Sequence[tuple[str, str]] = (),
    output_prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Normalize Diffusers/Fun Z-Image attention keys (fusing ``to_q/to_k/to_v`` -> ``qkv``,
    preserving quantized sidecars, and renaming ``to_out.0`` / ``norm_q`` / ``norm_k``)."""

    out: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()

    for key, val in raw.items():
        if key in consumed:
            continue

        if ".attention.to_q." in key:
            suffix = key.split(".attention.to_q.", 1)[1]
            k_key = key.replace(".attention.to_q.", ".attention.to_k.")
            v_key = key.replace(".attention.to_q.", ".attention.to_v.")
            if k_key in raw and v_key in raw:
                consumed.add(k_key)
                consumed.add(v_key)
                dst = key.replace(".attention.to_q.", ".attention.qkv.")
                if suffix == "comfy_quant":
                    out[f"{output_prefix}{dst}"] = val
                elif val.ndim >= 1 and val.shape[1:] == raw[k_key].shape[1:] == raw[v_key].shape[1:]:
                    out[f"{output_prefix}{dst}"] = torch.cat([val, raw[k_key], raw[v_key]], dim=0)
                else:
                    out[f"{output_prefix}{dst}"] = torch.maximum(torch.maximum(val, raw[k_key]), raw[v_key])
                continue
        if ".attention.to_k." in key or ".attention.to_v." in key:
            q_key = key.replace(".attention.to_k.", ".attention.to_q.").replace(".attention.to_v.", ".attention.to_q.")
            if q_key in raw:
                continue

        mapped = key
        for old_prefix, new_prefix in prefix_rewrites:
            if mapped.startswith(old_prefix):
                mapped = new_prefix + mapped[len(old_prefix) :]
                break
        if ".attention.to_out.0." in mapped:
            mapped = mapped.replace(".attention.to_out.0.", ".attention.out.")
        elif ".attention.norm_q." in mapped:
            mapped = mapped.replace(".attention.norm_q.", ".attention.q_norm.")
        elif ".attention.norm_k." in mapped:
            mapped = mapped.replace(".attention.norm_k.", ".attention.k_norm.")

        out[f"{output_prefix}{mapped}"] = val

    return out


def convert_diffusers_zimage_transformer(state_dict: Mapping[str, torch.Tensor], output_prefix: str = "") -> dict[str, torch.Tensor]:
    """Convert Diffusers / Unsloth ``ZImageTransformer2DModel`` keys (including
    quantized sidecars such as ``.weight_scale`` and ``.comfy_quant``) into
    Forge's native ``NextDiT`` state dict layout."""

    raw = {_strip_prefix(k): v for k, v in state_dict.items()}
    return normalize_zimage_attention_keys(
        raw,
        prefix_rewrites=(("all_x_embedder.2-1.", "x_embedder."), ("all_final_layer.2-1.", "final_layer.")),
        output_prefix=output_prefix,
    )


# region Diffusers & sharded directory loaders

zimage_diffusers_primary_file = diffusers_primary_file


def _zimage_post_pipeline(root: str, _sd: dict[str, torch.Tensor], metadata: dict) -> None:
    from backend.nn.zimage_variant import siglip_dirs, variant_from_diffusers_dir

    # Base and Turbo both declare ``ZImagePipeline``: the scheduler's shift (or an Omni SigLIP branch) tells them apart
    if variant := variant_from_diffusers_dir(root):
        metadata["zimage_variant"] = variant
    if dirs := siglip_dirs(root):
        metadata["zimage_siglip_dir"], metadata["zimage_siglip_processor_dir"] = dirs


def _has_zimage_weight_map_keys(keys: set[str]) -> bool:
    return "all_x_embedder.2-1.weight" in keys or ("cap_embedder.1.weight" in keys and "layers.0.adaLN_modulation.0.weight" in keys)


def _is_zimage_weight_map(weight_map: Mapping[str, object]) -> bool:
    keys = {_strip_prefix(k) for k in weight_map}
    if any(k.startswith("clip_text_pooled_proj.") for k in keys):
        return False
    if "cap_pad_token" not in keys and "x_pad_token" not in keys:
        return False
    return _has_zimage_weight_map_keys(keys)


def _read_shard_weight_map(directory: os.PathLike | str) -> dict | None:
    root = os.fspath(directory)
    for name in _SHARD_INDEX_FILES:
        index = _read_json(os.path.join(root, name))
        weight_map = index.get("weight_map") if index else None
        if isinstance(weight_map, dict):
            return weight_map
    return None


def _has_rejected_zimage_config(path: os.PathLike | str, *, check_class: bool = True) -> bool:
    cfg = _read_json(os.path.join(os.fspath(path), "config.json"))
    if not cfg:
        return False
    if "alignment_padding_mode" in cfg:
        return True
    if not check_class:
        return False
    cls_name = cfg.get("_class_name")
    return bool(cls_name) and cls_name != DIFFUSERS_CLASS


_DIR_SPEC = DiffusersDirSpec(
    label="Z-Image",
    class_tokens=(*DIFFUSERS_PIPELINE_CLASSES, "ZImage"),
    transformer_classes=(DIFFUSERS_CLASS,),
    weight_map_pred=_is_zimage_weight_map,
    convert_transformer=lambda raw: convert_diffusers_zimage_transformer(raw) if is_diffusers_zimage_transformer(raw) else raw,
    strip_prefix=True,
    components=(("text_encoder", "text_encoders.qwen3_4b.transformer.", lambda k: k if k.startswith("model.") else f"model.{k}"),),
    vae_kwargs={"convert_sd_vae": True},
    post_pipeline=_zimage_post_pipeline,
)


def is_zimage_diffusers_dir(path: os.PathLike | str) -> bool:
    """True when ``path`` is a Z-Image Diffusers pipeline directory."""

    transformer_dir = os.path.join(os.fspath(path), "transformer")
    if _has_rejected_zimage_config(transformer_dir, check_class=False):
        return False
    if (weight_map := _read_shard_weight_map(transformer_dir)) is not None and not _is_zimage_weight_map(weight_map):
        return False
    return _DIR_SPEC.is_pipeline(path)


def is_sharded_zimage_transformer_dir(path: os.PathLike | str) -> bool:
    """True when ``path`` is a standalone sharded Z-Image transformer directory."""

    if _has_rejected_zimage_config(path):
        return False
    if (weight_map := _read_shard_weight_map(path)) is not None and not _is_zimage_weight_map(weight_map):
        return False
    return _DIR_SPEC.is_sharded(path)


def is_zimage_checkpoint_dir(path: os.PathLike | str) -> bool:
    """True when ``path`` is a Z-Image Diffusers pipeline or sharded transformer directory."""

    return is_zimage_diffusers_dir(path) or is_sharded_zimage_transformer_dir(path)


def is_rejected_zimage_dir(path: os.PathLike | str) -> bool:
    """True when ``path`` is an unsupported Ming-Image or NewBie-Image folder
    that checkpoint scanning should prune instead of listing individual shards."""

    root = os.fspath(path)
    if not os.path.isdir(root):
        return False
    transformer_dir = os.path.join(root, "transformer")
    if os.path.isdir(transformer_dir):
        if _has_rejected_zimage_config(transformer_dir, check_class=False):
            return True
        weight_map = _read_shard_weight_map(transformer_dir)
        if weight_map is not None and not _is_zimage_weight_map(weight_map):
            keys = {_strip_prefix(k) for k in weight_map}
            if any(k.startswith("clip_text_pooled_proj.") for k in keys) or _has_zimage_weight_map_keys(keys) or _DIR_SPEC.is_pipeline(root):
                return True
        return False
    cfg = _read_json(os.path.join(root, "config.json"))
    if cfg and "alignment_padding_mode" in cfg:
        return True
    weight_map = _read_shard_weight_map(root)
    if weight_map is not None:
        keys = {_strip_prefix(k) for k in weight_map}
        if not _is_zimage_weight_map(weight_map):
            if any(k.startswith("clip_text_pooled_proj.") for k in keys) or _has_zimage_weight_map_keys(keys):
                return True
            if cfg and cfg.get("_class_name") == DIFFUSERS_CLASS:
                return True
        elif _has_rejected_zimage_config(root) and _has_zimage_weight_map_keys(keys):
            return True
    return False


def unsupported_zimage_dir_name(path: os.PathLike | str) -> str | None:
    """Return ``"NewBie-Image"`` or ``"Ming-Image"`` when ``path`` matches a
    rejected Z-Image config or shard-index signature."""

    root = os.fspath(path)
    if not os.path.isdir(root):
        return None
    transformer_dir = os.path.join(root, "transformer")
    transformer_cfg = _read_json(os.path.join(transformer_dir, "config.json")) or _read_json(os.path.join(root, "config.json")) or {}
    if "alignment_padding_mode" in transformer_cfg:
        return "Ming-Image"
    weight_map = _read_shard_weight_map(transformer_dir) if os.path.isdir(transformer_dir) else _read_shard_weight_map(root)
    if weight_map is None:
        return None
    keys = {_strip_prefix(k) for k in weight_map}
    if any(k.startswith("clip_text_pooled_proj.") for k in keys):
        return "NewBie-Image"
    if "cap_pad_token" not in keys and "x_pad_token" not in keys and _has_zimage_weight_map_keys(keys) and transformer_cfg.get("dim") in (None, 3840):
        return "Ming-Image"
    return None


load_zimage_diffusers_dir = _DIR_SPEC.load


# endregion


# region Bidirectional LoRA key mapping


def zimage_lora_key_map(sd: Mapping[str, torch.Tensor]) -> dict[str, object]:
    """Bidirectional LoRA key map for Z-Image across ComfyUI, Diffusers, PEFT,
    ai-toolkit, kohya, LyCORIS, and OneTrainer — bridging fused ``attention.qkv``
    and split ``attention.to_q`` / ``to_k`` / ``to_v`` as well as
    ``all_x_embedder.2-1`` / ``all_final_layer.2-1`` aliases."""

    key_map: dict[str, object] = {}

    for k in sd:
        if not (k.startswith("diffusion_model.") and k.endswith(".weight")):
            continue
        native = k[len("diffusion_model.") : -len(".weight")]
        register_dit_lora_key(key_map, native, k)

        if native == "x_embedder":
            register_dit_lora_key(key_map, "all_x_embedder.2-1", k)
        elif native.startswith("final_layer."):
            register_dit_lora_key(key_map, "all_final_layer.2-1." + native[len("final_layer.") :], k)
        elif native.endswith(".attention.out"):
            register_dit_lora_key(key_map, native[: -len(".out")] + ".to_out.0", k)
        elif native.endswith(".attention.q_norm"):
            register_dit_lora_key(key_map, native[: -len(".q_norm")] + ".norm_q", k)
        elif native.endswith(".attention.k_norm"):
            register_dit_lora_key(key_map, native[: -len(".k_norm")] + ".norm_k", k)
        elif native.endswith(".attention.qkv"):
            # Fused NextDiT checkpoint: map split Diffusers to_q/to_k/to_v LoRAs onto thirds
            stem = native[: -len(".qkv")]
            register_fused_dit_lora_slices(key_map, k, int(sd[k].shape[0]), (f"{stem}.to_q", f"{stem}.to_k", f"{stem}.to_v"))
        elif native.endswith(".attention.to_q"):
            # Split checkpoint: map fused qkv LoRAs via SplitTargets
            prefix = k[: -len(".to_q.weight")]
            register_split_dit_lora_key(key_map, sd, f"{native[: -len('.to_q')]}.qkv", (k, f"{prefix}.to_k.weight", f"{prefix}.to_v.weight"))

    return key_map


# endregion


# region Spectrum fast-forward & workflow advice


def fast_forward_zimage(dit, predictor, sigma, input_x, feature):
    """Spectrum pre-head fast-forward for Z-Image (``NextDiT``)."""

    internal_timestep = predictor.timestep(sigma).float()
    model_output = dit.compute_zimage_final(feature, internal_timestep, tuple(input_x.shape))
    return predictor.calculate_denoised(sigma, model_output.float(), input_x)


from backend.nn.dit_advice import zimage_workflow_advice as zimage_workflow_advice  # noqa: E402


# endregion
