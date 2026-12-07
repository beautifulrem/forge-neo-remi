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

import torch

from backend.nn.anima_diffusers import DiffusersDirSpec, diffusers_primary_file

DIFFUSERS_CLASS = "FluxTransformer2DModel"
PIPELINE_CLASS_TOKENS = ("FluxPipeline", "FluxFillPipeline", "FluxControlPipeline", "FluxKontextPipeline")

flux1_diffusers_primary_file = diffusers_primary_file


def is_diffusers_flux1_transformer(keys) -> bool:
    """A Diffusers ``FluxTransformer2DModel`` weight map (FLUX.2's and Bria FIBO's have their own markers)."""

    keys = set(keys)
    return "x_embedder.weight" in keys and "transformer_blocks.0.attn.norm_added_k.weight" in keys and "double_stream_modulation_img.linear.weight" not in keys and "caption_projection.0.linear.weight" not in keys


def convert_diffusers_flux1_transformer(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    from modules_forge.packages.comfy.utils import convert_diffusers_mmdit

    out = convert_diffusers_mmdit(sd, "")
    if not out:
        raise ValueError("not a Diffusers FLUX.1 transformer")
    return out


_DIR_SPEC = DiffusersDirSpec(
    label="FLUX.1",
    class_tokens=PIPELINE_CLASS_TOKENS,
    transformer_classes=(DIFFUSERS_CLASS,),
    weight_map_pred=is_diffusers_flux1_transformer,
    strict_index_transformer_class=True,
    convert_transformer=convert_diffusers_flux1_transformer,
    components=(
        ("text_encoder", "text_encoders.clip_l.transformer.", None),  # CLIPTextModel: text_model.*
        ("text_encoder_2", "text_encoders.t5xxl.transformer.", None),  # T5EncoderModel: shared.*, encoder.*
    ),
    vae_kwargs={"convert_sd_vae": True},
)

is_flux1_diffusers_dir = _DIR_SPEC.is_pipeline
is_sharded_flux1_transformer_dir = _DIR_SPEC.is_sharded
is_flux1_checkpoint_dir = _DIR_SPEC.is_checkpoint
load_flux1_diffusers_dir = _DIR_SPEC.load
