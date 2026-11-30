"""Diffusers folders of FLUX.1 (Remi): ``FluxPipeline`` ([dev], [schnell]), ``FluxFillPipeline`` (Fill),
``FluxControlPipeline`` (Depth / Canny) and ``FluxKontextPipeline`` folders, and a standalone sharded
``FluxTransformer2DModel`` folder.

The transformer goes back to the BFL / Comfy names ``backend.nn.flux`` loads through the converter the
single-file Diffusers path already uses (``comfy.utils.convert_diffusers_mmdit``: the exact inverse of
diffusers ``convert_flux_transformer_checkpoint_to_diffusers``); its ``x_embedder`` keeps its width, so
Fill (384 inputs) and Depth / Canny (128) are told apart as with their single files. A pipeline folder
also brings CLIP-L, T5-XXL and the VAE under the keys a bundled FLUX.1 checkpoint uses.
"""

from __future__ import annotations

import os

import torch

from backend.nn.anima_diffusers import _load_component_sd, diffusers_primary_file, is_pipeline_diffusers_dir, is_sharded_transformer_dir

DIFFUSERS_CLASS = "FluxTransformer2DModel"
PIPELINE_CLASS_TOKENS = ("FluxPipeline", "FluxFillPipeline", "FluxControlPipeline", "FluxKontextPipeline")

flux1_diffusers_primary_file = diffusers_primary_file


def is_diffusers_flux1_transformer(keys) -> bool:
    """A Diffusers ``FluxTransformer2DModel`` weight map (FLUX.2's and Bria FIBO's have their own markers)."""

    keys = set(keys)
    return "x_embedder.weight" in keys and "transformer_blocks.0.attn.norm_added_k.weight" in keys and "double_stream_modulation_img.linear.weight" not in keys and "caption_projection.0.linear.weight" not in keys


def is_flux1_diffusers_dir(path: os.PathLike | str) -> bool:
    """True for a local FLUX.1 pipeline folder ([dev], [schnell], Fill, Depth, Canny, Kontext)."""

    if not is_pipeline_diffusers_dir(path, class_tokens=PIPELINE_CLASS_TOKENS, transformer_class=DIFFUSERS_CLASS):
        return False
    from backend.nn.anima_diffusers import _read_json

    index = _read_json(os.path.join(os.fspath(path), "model_index.json")) or {}
    entry = index.get("transformer")
    # a FluxTransformer2DModel pipeline (Chroma / FLUX.2 / Bria name theirs); the class name alone could be a fork's
    return not (isinstance(entry, list) and len(entry) > 1 and entry[1] != DIFFUSERS_CLASS)


def is_sharded_flux1_transformer_dir(path: os.PathLike | str) -> bool:
    return is_sharded_transformer_dir(path, transformer_class=DIFFUSERS_CLASS, weight_map_pred=is_diffusers_flux1_transformer)


def is_flux1_checkpoint_dir(path: os.PathLike | str) -> bool:
    return is_flux1_diffusers_dir(path) or is_sharded_flux1_transformer_dir(path)


def convert_diffusers_flux1_transformer(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    from modules_forge.packages.comfy.utils import convert_diffusers_mmdit

    out = convert_diffusers_mmdit(sd, "")
    if not out:
        raise ValueError("not a Diffusers FLUX.1 transformer")
    return out


def _prefixed(component_dir: str, prefix: str) -> dict[str, torch.Tensor]:
    sd, _ = _load_component_sd(component_dir)
    return {prefix + k: v for k, v in sd.items()}


def load_flux1_diffusers_dir(directory: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """Load a FLUX.1 Diffusers pipeline folder (or a standalone sharded transformer folder) into Forge's
    unified checkpoint state dict: ``model.diffusion_model.*``, ``text_encoders.{clip_l,t5xxl}.transformer.*``
    and ``vae.*``."""

    root = os.fspath(directory)
    transformer_dir = os.path.join(root, "transformer")
    is_pipeline = os.path.isdir(transformer_dir)
    if not is_pipeline:
        transformer_dir = root

    raw, metadata = _load_component_sd(transformer_dir)
    if not raw:
        raise FileNotFoundError(f"FLUX.1 Diffusers directory has no transformer weights: {transformer_dir}")
    sd = {f"model.diffusion_model.{k}": v for k, v in convert_diffusers_flux1_transformer(raw).items()}
    del raw
    if not is_pipeline:
        return sd, dict(metadata or {})

    if os.path.isdir(te := os.path.join(root, "text_encoder")):  # CLIPTextModel: text_model.*
        sd.update(_prefixed(te, "text_encoders.clip_l.transformer."))
    if os.path.isdir(te := os.path.join(root, "text_encoder_2")):  # T5EncoderModel: shared.*, encoder.*
        sd.update(_prefixed(te, "text_encoders.t5xxl.transformer."))

    vae_dir = os.path.join(root, "vae")
    if os.path.isdir(vae_dir):
        vae_sd, _ = _load_component_sd(vae_dir)
        if "decoder.up_blocks.0.resnets.0.norm1.weight" in vae_sd:
            from modules_forge.packages.huggingface_guess.diffusers_convert import convert_vae_state_dict

            vae_sd = convert_vae_state_dict(vae_sd)
        sd.update({f"vae.{k}": v for k, v in vae_sd.items()})
        del vae_sd

    return sd, dict(metadata or {})
