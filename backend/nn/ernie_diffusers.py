"""HuggingFace Diffusers, quantization, LoRA & Spectrum helpers for ERNIE-Image (8B Apache-2.0).

Supports:
- ``baidu/ERNIE-Image`` and ``baidu/ERNIE-Image-Turbo`` Diffusers pipeline
  directories (``model_index.json`` + sharded ``transformer/`` +
  ``text_encoder/`` Ministral-3 + ``vae/`` FLUX.2 VAE);
- Standalone sharded ERNIE-Image ``transformer/`` directories;
- Sensitive-layer protection and INT8-ConvRot / FP8 rowwise quantization filters;
- Multi-trainer LoRA key mapping;
- Spectrum pre-head forecasting directly on ``ErnieImageModel.final_norm``
  (zero edits to upstream ``backend/nn/ernie.py``);
- Non-blocking workflow advice.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import torch

from backend.nn.anima_diffusers import (
    DiffusersDirSpec,
    diffusers_primary_file,
    dit_lora_key_map,
)
from backend.nn.anima_diffusers import (
    strip_diffusers_prefix as _strip_prefix,
)

DIFFUSERS_CLASS = "ErnieImageTransformer2DModel"
DIFFUSERS_PIPELINE_CLASS = "ErnieImagePipeline"
ERNIE_LICENSE = "Apache-2.0"

ERNIE_SENSITIVE_PREFIXES: tuple[str, ...] = (
    "x_embedder.",
    "text_proj.",
    "time_proj.",
    "time_embedding.",
    "adaLN_modulation.",
    "final_norm.",
    "final_linear.",
)

ERNIE_INT8_LINEAR_SUFFIXES: tuple[str, ...] = (
    ".self_attention.to_q.weight",
    ".self_attention.to_k.weight",
    ".self_attention.to_v.weight",
    ".self_attention.to_out.0.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.linear_fc2.weight",
)

_ERNIE_TURBO_RE = re.compile(r"(?:^|[-_ /])(?:turbo|distill(?:ed)?|8[-_]?steps?)(?:$|[-_ /.])", re.IGNORECASE)


def is_ernie_state_dict(state_dict: Mapping[str, torch.Tensor]) -> bool:
    """True when ``state_dict`` matches an ``ErnieImageModel`` checkpoint."""

    keys = {_strip_prefix(k) for k in state_dict}
    return "layers.0.adaLN_sa_ln.weight" in keys and (
        "layers.0.mlp.linear_fc2.weight" in keys or "final_norm.linear.weight" in keys
    )


# region Diffusers & sharded directories

ernie_diffusers_primary_file = diffusers_primary_file

_DIR_SPEC = DiffusersDirSpec(
    label="ERNIE-Image",
    class_tokens=(DIFFUSERS_PIPELINE_CLASS, "ErnieImage"),
    transformer_classes=(DIFFUSERS_CLASS,),
    weight_map_pred=lambda wm: "layers.0.adaLN_sa_ln.weight" in wm and "layers.0.mlp.linear_fc2.weight" in wm,
    components=(("text_encoder", "text_encoders.ministral3_3b.transformer.", lambda k: k.removeprefix("language_model.")),),
    vae_kwargs={"convert_sd_vae": True, "unwrap_quant_conv": True},
    post_pipeline=lambda _root, _sd, meta: meta.setdefault("license", ERNIE_LICENSE),
)

is_ernie_diffusers_dir = _DIR_SPEC.is_pipeline
is_sharded_ernie_transformer_dir = _DIR_SPEC.is_sharded
is_ernie_checkpoint_dir = _DIR_SPEC.is_checkpoint
load_ernie_diffusers_dir = _DIR_SPEC.load


# endregion


# region LoRA, Spectrum fast-forward & workflow advice


def ernie_lora_key_map(sd: Mapping[str, torch.Tensor]) -> dict[str, object]:
    """Map ERNIE-Image LoRA keys from all common trainers onto ``diffusion_model.*``."""

    return dit_lora_key_map(sd)


def fast_forward_ernie(dit, predictor, sigma, input_x, feature):
    """Spectrum pre-head fast-forward for ``ErnieImageModel``.

    Uses ``dit.final_norm`` as the zero-intrusion pre-head capture seam:
    recomputes timestep embedding ``c``, applies ``final_norm`` + ``final_linear``,
    slices image tokens ``:Hp*Wp``, unpatchifies, and converts via ``predictor``.
    """

    B, _, H, W = input_x.shape
    p = int(dit.patch_size)
    Hp, Wp = H // p, W // p
    N_img = Hp * Wp

    internal_timestep = predictor.timestep(sigma).float()
    if internal_timestep.ndim == 0:
        internal_timestep = internal_timestep.unsqueeze(0)
    if internal_timestep.shape[0] == 1 and B > 1:
        internal_timestep = internal_timestep.expand(B)

    sample = dit.time_proj(internal_timestep).to(feature.dtype)
    c = dit.time_embedding(sample)
    hidden = dit.final_norm(feature, c).type_as(feature)
    patches = dit.final_linear(hidden)[:, :N_img, :]
    model_output = patches.view(B, Hp, Wp, p, p, dit.out_channels).permute(0, 5, 1, 3, 2, 4).contiguous().view(B, dit.out_channels, H, W)
    return predictor.calculate_denoised(sigma, model_output.float(), input_x)


def ernie_workflow_advice(p, *, opts=None) -> list[str]:
    """Non-blocking workflow hints for ERNIE-Image (Base vs Turbo)."""

    sd_model = getattr(p, "sd_model", None)
    if sd_model is None or not (getattr(sd_model, "is_ernie_engine", False) or type(sd_model).__name__ == "ErnieImage"):
        return []

    from backend.nn.dit_registry import _prompt_and_checkpoint_names
    from remi.ui.sentence import Sentence

    ckpt_name, lora_names = _prompt_and_checkpoint_names(p)
    combined = " ".join([ckpt_name, *lora_names]).strip()
    is_turbo = bool(combined and _ERNIE_TURBO_RE.search(combined))

    advice: list[str] = []
    steps = getattr(p, "steps", None)
    cfg = getattr(p, "cfg_scale", None)
    if is_turbo:
        if (isinstance(steps, (int, float)) and steps >= 16) or (isinstance(cfg, (int, float)) and cfg > 1.5):
            advice.append(
                Sentence("ERNIE-Image Turbo detected with steps={{steps}}, cfg={{cfg}}: the distilled Turbo variant works best at ~8 steps with CFG 1.0.", steps=steps, cfg=cfg)
            )
    elif isinstance(steps, (int, float)) and steps <= 12 and isinstance(cfg, (int, float)) and cfg <= 1.2:
        advice.append(
            Sentence("ERNIE-Image Base (8B Apache-2.0) detected with steps={{steps}}, cfg={{cfg}}: undistilled Base typically needs ~28-50 steps with CFG 3.5-4.5.", steps=steps, cfg=cfg)
        )
    return advice


# endregion
