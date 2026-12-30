"""HuggingFace Diffusers folders of Qwen-Image, Qwen-Image-Edit and Qwen-Image-Edit 2509 / 2511 (Remi).

``Qwen/Qwen-Image``, ``Qwen/Qwen-Image-Edit``, ``Qwen/Qwen-Image-Edit-2509`` and ``Qwen/Qwen-Image-Edit-2511``
(``QwenImagePipeline`` / ``QwenImageEditPipeline`` / ``QwenImageEditPlusPipeline``: ``model_index.json`` + sharded
``transformer/`` + sharded ``text_encoder/`` + ``vae/``), and standalone sharded ``QwenImageTransformer2DModel``
folders, load into the state dict of the ComfyUI single files:

- the transformer's keys are ComfyUI's (``model.diffusion_model.`` prefixed); ``zero_cond_t`` in its
  ``config.json`` (Edit 2511) becomes ComfyUI's empty ``__index_timestep_zero__`` marker;
- the Qwen2.5-VL ``text_encoder``'s keys are ComfyUI's ``qwen_2.5_vl_7b`` (``text_encoders.qwen25_7b.``);
- the ``AutoencoderKLQwenImage`` VAE is converted to the native Wan VAE (``convert_diffusers_wan_vae``).

Qwen-Image-Layered (also a ``QwenImageTransformer2DModel``) is not claimed.
"""

from __future__ import annotations

import os

import torch

from backend.nn.anima_diffusers import (
    _DIFFUSERS_INDEX_FILES,
    DiffusersDirSpec,
    _dir_primary_safetensors,
    _read_json,
    diffusers_primary_file,
    maybe_convert_wan_vae,
)

TRANSFORMER_CLASS = "QwenImageTransformer2DModel"
PIPELINE_CLASSES = ("QwenImagePipeline", "QwenImageEditPipeline", "QwenImageEditPlusPipeline")
EDIT_PIPELINE_CLASSES = ("QwenImageEditPipeline", "QwenImageEditPlusPipeline")
TIMESTEP_ZERO_MARKER = "__index_timestep_zero__"
"""ComfyUI's marker key of Qwen-Image-Edit-2511 (``backend.nn.qwen.TIMESTEP_ZERO_MARKER``)"""
_LAYERED_KEYS = ("use_layer3d_rope", "use_additional_t_cond")
_LAYERED_PIPELINE_CLASSES = ("QwenImageLayeredPipeline",)
_UNSUPPORTED_TEXT_WIDTHS = {2560: "Mage-Flow"}

qwen_image_diffusers_primary_file = diffusers_primary_file


def pipeline_class(path: os.PathLike | str) -> str | None:
    """The ``_class_name`` of a Diffusers folder's ``model_index.json`` (None without one)."""

    for name in _DIFFUSERS_INDEX_FILES:
        index = _read_json(os.path.join(os.fspath(path), name))
        if index:
            return str(index.get("_class_name") or "") or None
    return None


def _unsupported_qwen_image_transformer_config(cfg: dict | None) -> str | None:
    if not cfg or cfg.get("_class_name") != TRANSFORMER_CLASS:
        return None
    if any(cfg.get(key) for key in _LAYERED_KEYS):
        return "Qwen-Image-Layered"
    width = cfg.get("joint_attention_dim")
    if isinstance(width, int) and not isinstance(width, bool):
        return _UNSUPPORTED_TEXT_WIDTHS.get(width)
    return None


def _is_qwen_image_transformer_config(cfg: dict | None) -> bool:
    return bool(cfg) and cfg.get("_class_name") == TRANSFORMER_CLASS and _unsupported_qwen_image_transformer_config(cfg) is None


def is_qwen_image_diffusers_dir(path: os.PathLike | str) -> bool:
    """A Qwen-Image / Qwen-Image-Edit (2509, 2511) Diffusers pipeline folder."""

    root = os.fspath(path)
    transformer_dir = os.path.join(root, "transformer")
    if not os.path.isdir(transformer_dir) or _dir_primary_safetensors(transformer_dir) is None:
        return False
    return pipeline_class(root) in PIPELINE_CLASSES and _is_qwen_image_transformer_config(_read_json(os.path.join(transformer_dir, "config.json")))


def is_sharded_qwen_image_transformer_dir(path: os.PathLike | str) -> bool:
    """A standalone (sharded) Qwen-Image ``transformer/`` folder."""

    root = os.fspath(path)
    if not os.path.isdir(root) or os.path.isdir(os.path.join(root, "transformer")) or _dir_primary_safetensors(root) is None:
        return False
    return _is_qwen_image_transformer_config(_read_json(os.path.join(root, "config.json")))


def is_qwen_image_checkpoint_dir(path: os.PathLike | str) -> bool:
    return is_qwen_image_diffusers_dir(path) or is_sharded_qwen_image_transformer_dir(path)


def unsupported_qwen_image_dir_name(path: os.PathLike | str) -> str | None:
    """Return ``"Qwen-Image-Layered"`` or ``"Mage-Flow"`` when ``path`` matches an
    unsupported Qwen-Image Diffusers pipeline or standalone transformer folder."""

    root = os.fspath(path)
    if not os.path.isdir(root):
        return None
    if pipeline_class(root) in _LAYERED_PIPELINE_CLASSES:
        return "Qwen-Image-Layered"
    transformer_dir = os.path.join(root, "transformer")
    cfg = (_read_json(os.path.join(transformer_dir, "config.json")) if os.path.isdir(transformer_dir) else None) or _read_json(os.path.join(root, "config.json"))
    return _unsupported_qwen_image_transformer_config(cfg)


def is_rejected_qwen_image_dir(path: os.PathLike | str) -> bool:
    """True when ``path`` is an unsupported Qwen-Image-Layered or Mage-Flow folder
    that checkpoint scanning should prune instead of listing individual shards."""

    return unsupported_qwen_image_dir_name(path) is not None


def is_qwen_image_edit_dir(path: os.PathLike | str) -> bool:
    """A Qwen-Image-Edit pipeline folder, by its ``model_index.json`` (the folder's name may not say "edit")."""

    return os.path.isdir(os.fspath(path)) and pipeline_class(path) in EDIT_PIPELINE_CLASSES


def _qwen_image_post_transformer(_root: str, transformer_dir: str, _is_pipeline: bool, sd: dict[str, torch.Tensor], _metadata: dict) -> None:
    cfg = _read_json(os.path.join(transformer_dir, "config.json")) or {}
    if cfg.get("zero_cond_t"):  # Qwen-Image-Edit-2511: references at timestep 0
        sd.setdefault(f"model.diffusion_model.{TIMESTEP_ZERO_MARKER}", torch.empty(0))


load_qwen_image_diffusers_dir = DiffusersDirSpec(
    label="Qwen-Image",
    class_tokens=PIPELINE_CLASSES,
    transformer_classes=(TRANSFORMER_CLASS,),
    components=(("text_encoder", "text_encoders.qwen25_7b.", None),),
    vae_kwargs={"convert": maybe_convert_wan_vae},
    post_transformer=_qwen_image_post_transformer,
).load
