"""Standalone HuggingFace Transformers loader for ZoeDepth (``ZoeD_M12_N.pt``).

Replaces the vendored ZoeDepth + MiDaS repository while preserving exact
checkpoint compatibility with ``ZoeD_M12_N.pt`` and verified output parity.
"""

from __future__ import annotations

import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from transformers import BeitConfig, ZoeDepthConfig, ZoeDepthForDepthEstimation

from annotator.annotator_path import models_path
from modules import devices

_RE_BLOCK = re.compile(r"^core\.core\.pretrained\.model\.blocks\.(\d+)\.(.+)$")
_RE_POST = re.compile(r"^core\.core\.pretrained\.act_postprocess(\d+)\.(.+)$")
_RE_RN = re.compile(r"^core\.core\.scratch\.layer(\d+)_rn\.weight$")
_RE_REFINE = re.compile(r"^core\.core\.scratch\.refinenet(\d+)\.(.+)$")
_RE_OUTCONV = re.compile(r"^core\.core\.scratch\.output_conv\.(\d+)\.(weight|bias)$")
_RE_METRIC_LIST = re.compile(r"^(attractors|projectors)\.(\d+)\._net\.(\d+)\.(weight|bias)$")
_RE_METRIC_SINGLE = re.compile(r"^(seed_bin_regressor|seed_projector)\._net\.(\d+)\.(weight|bias)$")

_BLOCK_SIMPLE = {
    "norm1.weight": "layernorm_before.weight",
    "norm1.bias": "layernorm_before.bias",
    "norm2.weight": "layernorm_after.weight",
    "norm2.bias": "layernorm_after.bias",
    "gamma_1": "lambda_1",
    "gamma_2": "lambda_2",
    "attn.q_bias": "attention.attention.query.bias",
    "attn.v_bias": "attention.attention.value.bias",
    "attn.proj.weight": "attention.output.dense.weight",
    "attn.proj.bias": "attention.output.dense.bias",
    "attn.relative_position_bias_table": "attention.attention.relative_position_bias.relative_position_bias_table",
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

_OUTCONV_MAP = {"0": "conv1", "2": "conv2", "4": "conv3"}
_NET_LAYER_MAP = {"0": "conv1", "2": "conv2"}


def remap_zoedepth_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remap isl-org/ZoeDepth ``ZoeD_M12_N.pt`` weights to HuggingFace ZoeDepth keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k in (
            "core.core.pretrained.model.fc_norm.weight",
            "core.core.pretrained.model.fc_norm.bias",
            "core.core.pretrained.model.head.weight",
            "core.core.pretrained.model.head.bias",
            "conditional_log_binomial.log_binomial_transform.K_minus_1",
            "conditional_log_binomial.log_binomial_transform.k_idx",
        ) or k.endswith(".relative_position_index"):
            continue

        if k == "core.core.pretrained.model.cls_token":
            out["backbone.embeddings.cls_token"] = v
            continue
        if k.startswith("core.core.pretrained.model.patch_embed.proj."):
            out["backbone.embeddings.patch_embeddings.projection." + k.rsplit(".", 1)[1]] = v
            continue
        if m := _RE_BLOCK.match(k):
            idx, rest = m.group(1), m.group(2)
            prefix = f"backbone.encoder.layer.{idx}."
            if rest == "attn.qkv.weight":
                q, kk, vv = v.chunk(3, dim=0)
                out[f"{prefix}attention.attention.query.weight"] = q
                out[f"{prefix}attention.attention.key.weight"] = kk
                out[f"{prefix}attention.attention.value.weight"] = vv
            elif rest in _BLOCK_SIMPLE:
                out[prefix + _BLOCK_SIMPLE[rest]] = v
            else:
                raise KeyError(f"Unmapped ZoeDepth block key: {k}")
            continue

        if m := _RE_POST.match(k):
            stage = int(m.group(1)) - 1
            rest = m.group(2)
            if rest.startswith("0.project.0."):
                out[f"neck.reassemble_stage.readout_projects.{stage}.0.{rest.rsplit('.', 1)[1]}"] = v
            elif rest.startswith("3."):
                out[f"neck.reassemble_stage.layers.{stage}.projection.{rest.rsplit('.', 1)[1]}"] = v
            elif rest.startswith("4."):
                out[f"neck.reassemble_stage.layers.{stage}.resize.{rest.rsplit('.', 1)[1]}"] = v
            else:
                raise KeyError(f"Unmapped ZoeDepth act_postprocess key: {k}")
            continue
        if m := _RE_RN.match(k):
            out[f"neck.convs.{int(m.group(1)) - 1}.weight"] = v
            continue
        if m := _RE_REFINE.match(k):
            layer = 4 - int(m.group(1))
            out[f"neck.fusion_stage.layers.{layer}.{_REFINE_MAP[m.group(2)]}"] = v
            continue
        if m := _RE_OUTCONV.match(k):
            out[f"relative_head.{_OUTCONV_MAP[m.group(1)]}.{m.group(2)}"] = v
            continue

        if k.startswith(("conv2.", "conditional_log_binomial.")):
            out["metric_head." + k] = v
            continue
        if m := _RE_METRIC_LIST.match(k):
            kind, idx, sub, wb = m.groups()
            out[f"metric_head.{kind}.{idx}.{_NET_LAYER_MAP[sub]}.{wb}"] = v
            continue
        if m := _RE_METRIC_SINGLE.match(k):
            kind, sub, wb = m.groups()
            out[f"metric_head.{kind}.{_NET_LAYER_MAP[sub]}.{wb}"] = v
            continue

        raise KeyError(f"Unmapped ZoeDepth key: {k}")
    return out


def _midas_minimal_size(width: int, height: int, target_w: int = 512, target_h: int = 384) -> tuple[int, int]:
    scale_h = target_h / height
    scale_w = target_w / width
    if abs(1.0 - scale_w) < abs(1.0 - scale_h):
        scale_h = scale_w
    else:
        scale_w = scale_h
    new_h = int(np.round(scale_h * height / 32.0) * 32)
    new_w = int(np.round(scale_w * width / 32.0) * 32)
    return max(new_h, 32), max(new_w, 32)


def _infer_pad(model: ZoeDepthForDepthEstimation, x: torch.Tensor) -> torch.Tensor:
    pad_h = int(np.sqrt(x.shape[2] / 2) * 3)
    pad_w = int(np.sqrt(x.shape[3] / 2) * 3)
    padded = F.pad(x, [pad_w, pad_w, pad_h, pad_h], mode="reflect")
    new_h, new_w = _midas_minimal_size(padded.shape[3], padded.shape[2])
    inp = F.interpolate(padded, size=(new_h, new_w), mode="bilinear", align_corners=True)
    inp = (inp - 0.5) / 0.5
    out = model(pixel_values=inp).predicted_depth.unsqueeze(1)
    if out.shape[-2:] != padded.shape[-2:]:
        out = F.interpolate(out, size=padded.shape[-2:], mode="bicubic", align_corners=False)
    if pad_h > 0:
        out = out[:, :, pad_h:-pad_h, :]
    if pad_w > 0:
        out = out[:, :, :, pad_w:-pad_w]
    return out


class ZoeDetector:
    model_dir = os.path.join(models_path, "zoedepth")

    def __init__(self):
        self.model = None
        self.device = devices.get_device_for("controlnet")

    def load_model(self):
        remote_model_path = "https://huggingface.co/lllyasviel/Annotators/resolve/main/ZoeD_M12_N.pt"
        modelpath = os.path.join(self.model_dir, "ZoeD_M12_N.pt")
        if not os.path.exists(modelpath):
            from modules.modelloader import load_file_from_url

            load_file_from_url(remote_model_path, model_dir=self.model_dir)
        cfg = ZoeDepthConfig(
            backbone_config=BeitConfig(
                image_size=384,
                patch_size=16,
                num_channels=3,
                hidden_size=1024,
                num_hidden_layers=24,
                num_attention_heads=16,
                intermediate_size=4096,
                out_features=["stage6", "stage12", "stage18", "stage24"],
                reshape_hidden_states=False,
                use_relative_position_bias=True,
            ),
            neck_hidden_sizes=[256, 512, 1024, 1024],
            fusion_hidden_size=256,
            bin_centers_type="softplus",
            bin_embedding_dim=128,
            num_attractors=[16, 8, 4, 1],
            attractor_alpha=1000,
            attractor_gamma=2,
            attractor_kind="mean",
            min_temp=0.0212,
            max_temp=50.0,
            bin_configurations=[{"n_bins": 64, "min_depth": 0.001, "max_depth": 10.0}],
        )
        model = ZoeDepthForDepthEstimation(cfg)
        raw = torch.load(modelpath, map_location="cpu", weights_only=False)
        raw_sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        model.load_state_dict(remap_zoedepth_state_dict(raw_sd), strict=True)
        model.eval()
        self.model = model.to(self.device)

    def unload_model(self):
        if self.model is not None:
            self.model.cpu()

    def __call__(self, input_image):
        if self.model is None:
            self.load_model()
        self.model.to(self.device)

        assert input_image.ndim == 3
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(input_image)).to(device=self.device, dtype=torch.float32) / 255.0
            x = x.permute(2, 0, 1).unsqueeze(0)
            out = _infer_pad(self.model, x)
            out_flip = _infer_pad(self.model, torch.flip(x, dims=[3]))
            depth = ((out + torch.flip(out_flip, dims=[3])) * 0.5)[0, 0].cpu().numpy()

            vmin = np.percentile(depth, 2)
            vmax = np.percentile(depth, 85)
            depth = (depth - vmin) / (vmax - vmin)
            depth = 1.0 - depth
            return (depth * 255.0).clip(0, 255).astype(np.uint8)
