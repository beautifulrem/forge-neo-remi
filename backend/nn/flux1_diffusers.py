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

from backend.nn.anima_diffusers import (
    diffusers_primary_file,
    is_pipeline_diffusers_dir,
    is_sharded_transformer_dir,
    load_diffusers_component_dir,
    load_diffusers_transformer_dir,
    load_diffusers_vae_dir,
)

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


def load_flux1_diffusers_dir(directory: os.PathLike | str) -> tuple[dict[str, torch.Tensor], dict]:
    """Load a FLUX.1 Diffusers pipeline folder (or a standalone sharded transformer folder) into Forge's
    unified checkpoint state dict: ``model.diffusion_model.*``, ``text_encoders.{clip_l,t5xxl}.transformer.*``
    and ``vae.*``."""

    root = os.fspath(directory)
    raw, metadata, is_pipeline, _dir = load_diffusers_transformer_dir(root, "FLUX.1")
    sd = {f"model.diffusion_model.{k}": v for k, v in convert_diffusers_flux1_transformer(raw).items()}
    del raw
    if not is_pipeline:
        return sd, dict(metadata or {})

    load_diffusers_component_dir(root, "text_encoder", "text_encoders.clip_l.transformer.", sd)  # CLIPTextModel: text_model.*
    load_diffusers_component_dir(root, "text_encoder_2", "text_encoders.t5xxl.transformer.", sd)  # T5EncoderModel: shared.*, encoder.*
    load_diffusers_vae_dir(root, sd, convert_sd_vae=True)

    return sd, dict(metadata or {})
