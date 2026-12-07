"""Diffusers / sharded checkpoint and LoRA support for FLUX.3 Image Klein.

Handles:
- complete ``black-forest-labs/flux-3-image-klein[-base]`` Diffusers folders
  (``model_index.json`` / ``modular_model_index.json`` + sharded ``transformer/``
  + ``text_encoder/`` (Qwen3-VL-4B) + ``vae/`` (FLUX.2 VAE));
- standalone sharded ``transformer/`` folders and single-file Diffusers
  transformers (including TorchAO ``_weight_qdata`` FP8/INT8 packages once
  ``convert_quantization`` has run);
- LoRA key maps for native (BFL / ComfyUI) and Diffusers / PEFT trainers,
  including split q/k/v LoRAs on a fused-``qkv`` checkpoint.

Native keys follow the BFL layout used by ``backend/nn/flux3.py``.
"""

from __future__ import annotations

import torch

from backend.nn.anima_diffusers import (
    DiffusersDirSpec,
    diffusers_primary_file,
    normalize_qwen_vl_key,
    register_dit_lora_key,
)
from backend.nn.anima_diffusers import (
    strip_diffusers_prefix as _strip_prefix,
)

DIFFUSERS_CLASS = "Flux3Transformer2DModel"

_EXACT = {
    "timestep_embedder.linear_1": "time_in.in_layer",
    "timestep_embedder.linear_2": "time_in.out_layer",
    "target_timestep_embedder.linear_1": "ref_time_in.in_layer",
    "target_timestep_embedder.linear_2": "ref_time_in.out_layer",
    "proj_out": "final_layer.image.linear",
    "norm_out.linear": "final_layer.image.adaLN_modulation.1",
}
_PREFIX = (
    ("x_embedders.", "emb_in."),
    ("context_embedder.", "txt_in."),
    ("mode_blocks.", "content_mode_blocks."),
    ("single_transformer_blocks.", "single_blocks."),
)
_BLOCK = (
    ("attn.to_qkv", "qkv"),
    ("attn.to_q", "q_proj"),
    ("attn.to_k", "k_proj"),
    ("attn.to_v", "v_proj"),
    ("attn.to_out.0", "attn_out"),
    ("attn.norm_q", "norm.query_norm"),
    ("attn.norm_k", "norm.key_norm"),
    ("ff.linear_in", "mlp_in"),
    ("ff.linear_out", "mlp_out"),
)
_PARAMS = ("weight", "bias", "weight_scale", "input_scale", "comfy_quant", "scale")


def is_diffusers_flux3_transformer(state_dict: dict) -> bool:
    """True for Diffusers ``Flux3Transformer2DModel`` state dicts."""

    keys = {_strip_prefix(k) for k in state_dict}
    return "early_stream_modulations.image.linear.weight" in keys and ("x_embedders.image.weight" in keys or any(k.startswith("single_transformer_blocks.0.") for k in keys))


def _split_param(key: str) -> tuple[str, str]:
    module, _, param = key.rpartition(".")
    if param in _PARAMS and module:
        return module, param
    return key, ""


def _translate_module(
    module: str,
    exact: dict[str, str],
    prefixes: tuple[tuple[str, str], ...],
    mod_src: str,
    mod_dst: str,
    blocks: tuple[tuple[str, str], ...],
) -> str:
    if module in exact:
        return exact[module]
    for src, dst in prefixes:
        if (module + ".").startswith(src):
            module = (dst + (module + ".")[len(src) :])[:-1]
            break
    if module.startswith(("early_stream_modulations.", "single_stream_modulations.")) and module.endswith(mod_src):
        return module[: -len(mod_src)] + mod_dst
    for src, dst in blocks:
        if module.endswith("." + src):
            return module[: -len(src)] + dst
    return module


def diffusers_to_native_module(module: str) -> str:
    """A Diffusers module path (no parameter name) as its native FLUX.3 path."""

    return _translate_module(module, _EXACT, _PREFIX, ".linear", ".lin", _BLOCK)


def convert_diffusers_flux3_transformer(state_dict: dict[str, torch.Tensor], output_prefix: str = "") -> dict[str, torch.Tensor]:
    """Diffusers ``Flux3Transformer2DModel`` keys (and quantized sidecars such as
    ``.weight_scale`` / ``.comfy_quant``) as native FLUX.3 keys. The output
    adaLN produces [scale, shift] in Diffusers and [shift, scale] natively."""

    out: dict[str, torch.Tensor] = {}
    for raw_key, value in state_dict.items():
        key = _strip_prefix(raw_key)
        if key.startswith("repa_projectors."):  # training-only heads
            continue
        module, param = _split_param(key)
        native = diffusers_to_native_module(module)
        if native == "final_layer.image.adaLN_modulation.1" and param == "weight" and value.ndim >= 1 and value.is_floating_point():
            scale, shift = value.chunk(2, dim=0)
            value = torch.cat([shift, scale], dim=0)
        out[f"{output_prefix}{native}.{param}" if param else f"{output_prefix}{native}"] = value
    return out


# region Diffusers folders

flux3_diffusers_primary_file = diffusers_primary_file

_DIR_SPEC = DiffusersDirSpec(
    label="FLUX.3",
    class_tokens=("Flux3",),
    transformer_classes=(DIFFUSERS_CLASS,),
    weight_map_pred=lambda wm: any(k in wm for k in ("early_stream_modulations.image.linear.weight", "early_stream_modulations.image.lin.weight")),
    convert_transformer=lambda raw: convert_diffusers_flux3_transformer(raw) if is_diffusers_flux3_transformer(raw) else raw,
    components=(("text_encoder", "text_encoders.qwen3vl_4b.transformer.", normalize_qwen_vl_key),),
    vae_kwargs={"convert_sd_vae": True, "unwrap_quant_conv": True},
)

is_flux3_diffusers_dir = _DIR_SPEC.is_pipeline
is_sharded_flux3_transformer_dir = _DIR_SPEC.is_sharded
is_flux3_checkpoint_dir = _DIR_SPEC.is_checkpoint
load_flux3_diffusers_dir = _DIR_SPEC.load


# endregion

# region LoRA

_NATIVE_TO_DIFF_EXACT = {dst: src for src, dst in _EXACT.items()}
_NATIVE_TO_DIFF_PREFIX = tuple((dst, src) for src, dst in _PREFIX)
_NATIVE_TO_DIFF_BLOCK = tuple((dst, src) for src, dst in _BLOCK if src != "attn.to_qkv")


def flux3_lora_key_map(sd: dict[str, torch.Tensor]) -> dict[str, object]:
    """LoRA keys of every common trainer naming onto the loaded FLUX.3 model's
    ``diffusion_model.*`` weights (or slices of a fused ``qkv``)."""

    key_map: dict[str, object] = {}

    def diffusers_name(native: str) -> str:
        return _translate_module(native, _NATIVE_TO_DIFF_EXACT, _NATIVE_TO_DIFF_PREFIX, ".lin", ".linear", _NATIVE_TO_DIFF_BLOCK)

    for k in sd:
        if not (k.startswith("diffusion_model.") and k.endswith(".weight")):
            continue
        native = k[len("diffusion_model.") : -len(".weight")]
        register_dit_lora_key(key_map, native, k)
        register_dit_lora_key(key_map, diffusers_name(native), k)
        if native.endswith(".qkv"):  # fused checkpoint: split q/k/v LoRAs address thirds
            third = sd[k].shape[0] // 3
            stem = native[: -len(".qkv")]
            diff_stem = diffusers_name(f"{stem}.attn_out")[: -len("attn.to_out.0")]
            for i, (nat, diff) in enumerate((("q_proj", "attn.to_q"), ("k_proj", "attn.to_k"), ("v_proj", "attn.to_v"))):
                target = (k, (0, i * third, third))
                register_dit_lora_key(key_map, f"{stem}.{nat}", target)
                register_dit_lora_key(key_map, f"{diff_stem}{diff}", target)
    return key_map


# endregion
