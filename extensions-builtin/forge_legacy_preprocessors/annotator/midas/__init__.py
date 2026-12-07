"""Standalone HuggingFace Transformers loader for MiDaS DPT-Hybrid (``dpt_hybrid-midas-501f0c75.pt``).

Replaces the vendored MiDaS/timm backbone while preserving exact checkpoint
compatibility with ``dpt_hybrid-midas-501f0c75.pt`` and identical depth/normal
postprocessing.
"""

from __future__ import annotations

import os
import re

import cv2
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
from transformers import DPTConfig, DPTForDepthEstimation

from annotator.annotator_path import models_path
from annotator.util import resolve_checkpoint, safe_torch_load
from modules import devices

base_model_path = os.path.join(models_path, "midas")
old_modeldir = os.path.dirname(os.path.realpath(__file__))
remote_model_path = "https://huggingface.co/lllyasviel/ControlNet/resolve/main/annotator/ckpts/dpt_hybrid-midas-501f0c75.pt"

_RE_BIT_BLOCK = re.compile(r"^pretrained\.model\.patch_embed\.backbone\.stages\.(\d+)\.blocks\.(\d+)\.(.+)$")
_RE_VIT_BLOCK = re.compile(r"^pretrained\.model\.blocks\.(\d+)\.(.+)$")
_RE_POST = re.compile(r"^pretrained\.act_postprocess(\d+)\.(.+)$")
_RE_RN = re.compile(r"^scratch\.layer(\d+)_rn\.weight$")
_RE_REFINE = re.compile(r"^scratch\.refinenet(\d+)\.(.+)$")
_RE_OUTCONV = re.compile(r"^scratch\.output_conv\.(\d+)\.(weight|bias)$")

_VIT_BLOCK_MAP = {
    "norm1.weight": "layernorm_before.weight",
    "norm1.bias": "layernorm_before.bias",
    "norm2.weight": "layernorm_after.weight",
    "norm2.bias": "layernorm_after.bias",
    "attn.proj.weight": "attention.output.dense.weight",
    "attn.proj.bias": "attention.output.dense.bias",
    "mlp.fc1.weight": "intermediate.dense.weight",
    "mlp.fc1.bias": "intermediate.dense.bias",
    "mlp.fc2.weight": "output.dense.weight",
    "mlp.fc2.bias": "output.dense.bias",
}

_REFINE_MAP = {
    "out_conv.weight": "projection.weight",
    "out_conv.bias": "projection.bias",
    "resConfUnit1.conv1.weight": "residual_layer1.convolution1.weight",
    "resConfUnit1.conv1.bias": "residual_layer1.convolution1.bias",
    "resConfUnit1.conv2.weight": "residual_layer1.convolution2.weight",
    "resConfUnit1.conv2.bias": "residual_layer1.convolution2.bias",
    "resConfUnit2.conv1.weight": "residual_layer2.convolution1.weight",
    "resConfUnit2.conv1.bias": "residual_layer2.convolution1.bias",
    "resConfUnit2.conv2.weight": "residual_layer2.convolution2.weight",
    "resConfUnit2.conv2.bias": "residual_layer2.convolution2.bias",
}

_EXACT_MAP = {
    "pretrained.model.cls_token": "dpt.embeddings.cls_token",
    "pretrained.model.pos_embed": "dpt.embeddings.position_embeddings",
    "pretrained.model.patch_embed.proj.weight": "dpt.embeddings.projection.weight",
    "pretrained.model.patch_embed.proj.bias": "dpt.embeddings.projection.bias",
    "pretrained.model.patch_embed.backbone.stem.conv.weight": "dpt.embeddings.backbone.bit.embedder.convolution.weight",
    "pretrained.model.patch_embed.backbone.stem.norm.weight": "dpt.embeddings.backbone.bit.embedder.norm.weight",
    "pretrained.model.patch_embed.backbone.stem.norm.bias": "dpt.embeddings.backbone.bit.embedder.norm.bias",
    "pretrained.model.norm.weight": "dpt.layernorm.weight",
    "pretrained.model.norm.bias": "dpt.layernorm.bias",
}

_IGNORE_KEYS = frozenset({"pretrained.model.head.weight", "pretrained.model.head.bias"})


def build_midas_dpt_hybrid() -> DPTForDepthEstimation:
    """Build HuggingFace ``DPTForDepthEstimation`` matching ``dpt_hybrid-midas-501f0c75.pt``."""
    cfg = DPTConfig(
        is_hybrid=True,
        image_size=384,
        patch_size=16,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        reassemble_factors=[1, 1, 1, 0.5],
        neck_hidden_sizes=[256, 512, 768, 768],
        fusion_hidden_size=256,
        backbone_out_indices=[2, 5, 8, 11],
        readout_type="project",
        use_batch_norm_in_fusion_residual=False,
    )
    return DPTForDepthEstimation(cfg)


def remap_midas_dpt_hybrid_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remap ISL MiDaS ``dpt_hybrid-midas-501f0c75.pt`` weights to HuggingFace DPT keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k in _IGNORE_KEYS:
            continue
        if mapped := _EXACT_MAP.get(k):
            out[mapped] = v
            continue
        if m := _RE_BIT_BLOCK.match(k):
            out[f"dpt.embeddings.backbone.bit.encoder.stages.{m.group(1)}.layers.{m.group(2)}.{m.group(3)}"] = v
            continue
        if m := _RE_VIT_BLOCK.match(k):
            idx, rest = m.group(1), m.group(2)
            prefix = f"dpt.encoder.layer.{idx}."
            if rest in ("attn.qkv.weight", "attn.qkv.bias"):
                suffix = rest.rsplit(".", 1)[1]
                q, kk, vv = v.chunk(3, dim=0)
                out[f"{prefix}attention.attention.query.{suffix}"] = q
                out[f"{prefix}attention.attention.key.{suffix}"] = kk
                out[f"{prefix}attention.attention.value.{suffix}"] = vv
            elif rest in _VIT_BLOCK_MAP:
                out[prefix + _VIT_BLOCK_MAP[rest]] = v
            else:
                raise KeyError(f"Unmapped MiDaS ViT block key: {k}")
            continue
        if m := _RE_POST.match(k):
            stage, rest = int(m.group(1)) - 1, m.group(2)
            wb = rest.rsplit(".", 1)[1]
            if rest.startswith("0.project.0."):
                out[f"neck.reassemble_stage.readout_projects.{stage}.0.{wb}"] = v
            elif rest.startswith("3."):
                out[f"neck.reassemble_stage.layers.{stage}.projection.{wb}"] = v
            elif rest.startswith("4."):
                out[f"neck.reassemble_stage.layers.{stage}.resize.{wb}"] = v
            else:
                raise KeyError(f"Unmapped MiDaS act_postprocess key: {k}")
            continue
        if m := _RE_RN.match(k):
            out[f"neck.convs.{int(m.group(1)) - 1}.weight"] = v
            continue
        if m := _RE_REFINE.match(k):
            out[f"neck.fusion_stage.layers.{4 - int(m.group(1))}.{_REFINE_MAP[m.group(2)]}"] = v
            continue
        if m := _RE_OUTCONV.match(k):
            out[f"head.head.{m.group(1)}.{m.group(2)}"] = v
            continue
        raise KeyError(f"Unmapped MiDaS DPT-Hybrid key: {k}")
    return out


class MiDaSInference(nn.Module):
    MODEL_TYPES_ISL = ["dpt_hybrid"]

    def __init__(self, model_type: str = "dpt_hybrid"):
        super().__init__()
        if model_type != "dpt_hybrid":
            raise ValueError(f"model_type '{model_type}' not implemented")
        model_path = resolve_checkpoint("dpt_hybrid-midas-501f0c75.pt", remote_model_path, base_model_path, old_modeldir)
        dpt = build_midas_dpt_hybrid()
        raw = safe_torch_load(model_path)
        raw_sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        dpt.load_state_dict(remap_midas_dpt_hybrid_state_dict(raw_sd), strict=True)
        dpt.eval()
        self.model = dpt

    def train(self, mode: bool = True):
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            _, _, h, w = x.shape
            emb = self.model.dpt.embeddings(x, interpolate_pos_encoding=True)
            enc = self.model.dpt.encoder(emb.last_hidden_states, output_hidden_states=True)
            hs = [*emb.intermediate_activations, *(enc.hidden_states[i + 1] for i in self.model.config.backbone_out_indices[2:])]
            return self.model.head(self.model.neck(hs, h // 16, w // 16))


model = None


def unload_midas_model():
    global model
    if model is not None:
        model = model.cpu()


def apply_midas(input_image, a=np.pi * 2.0, bg_th=0.1):
    global model
    if model is None:
        model = MiDaSInference(model_type="dpt_hybrid")
    if devices.get_device_for("controlnet").type != "mps":
        model = model.to(devices.get_device_for("controlnet"))

    assert input_image.ndim == 3
    image_depth = input_image
    with torch.no_grad():
        image_depth = torch.from_numpy(image_depth).float()
        if devices.get_device_for("controlnet").type != "mps":
            image_depth = image_depth.to(devices.get_device_for("controlnet"))
        image_depth = image_depth / 127.5 - 1.0
        image_depth = rearrange(image_depth, "h w c -> 1 c h w")
        depth = model(image_depth)[0]

        depth_pt = depth.clone()
        depth_pt -= torch.min(depth_pt)
        depth_pt /= torch.max(depth_pt)
        depth_pt = depth_pt.cpu().numpy()
        depth_image = (depth_pt * 255.0).clip(0, 255).astype(np.uint8)

        depth_np = depth.cpu().numpy()
        x = cv2.Sobel(depth_np, cv2.CV_32F, 1, 0, ksize=3)
        y = cv2.Sobel(depth_np, cv2.CV_32F, 0, 1, ksize=3)
        z = np.ones_like(x) * a
        x[depth_pt < bg_th] = 0
        y[depth_pt < bg_th] = 0
        normal = np.stack([x, y, z], axis=2)
        normal /= np.sum(normal**2.0, axis=2, keepdims=True) ** 0.5
        normal_image = (normal * 127.5 + 127.5).clip(0, 255).astype(np.uint8)[:, :, ::-1]

        return depth_image, normal_image
