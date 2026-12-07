"""Standalone pure-PyTorch UPerNet head and inference pipeline for UniFormer ADE20K.

Replaces the vendored mmcv/mmseg framework while preserving exact state_dict
compatibility with ``upernet_global_small.pth`` and bit-exact preprocessing/output.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .uniformer import UniFormer

# Standard 150-class ADE20K RGB palette (matching mmseg ade_palette()).
ADE_PALETTE = np.array(
    [
        [120, 120, 120], [180, 120, 120], [6, 230, 230], [80, 50, 50],
        [4, 200, 3], [120, 120, 80], [140, 140, 140], [204, 5, 255],
        [230, 230, 230], [4, 250, 7], [224, 5, 255], [235, 255, 7],
        [150, 5, 61], [120, 120, 70], [8, 255, 51], [255, 6, 82],
        [143, 255, 140], [204, 255, 4], [255, 51, 7], [204, 70, 3],
        [0, 102, 200], [61, 230, 250], [255, 6, 51], [11, 102, 255],
        [255, 7, 71], [255, 9, 224], [9, 7, 230], [220, 220, 220],
        [255, 9, 92], [112, 9, 255], [8, 255, 214], [7, 255, 224],
        [255, 184, 6], [10, 255, 71], [255, 41, 10], [7, 255, 255],
        [224, 255, 8], [102, 8, 255], [255, 61, 6], [255, 194, 7],
        [255, 122, 8], [0, 255, 20], [255, 8, 41], [255, 5, 153],
        [6, 51, 255], [235, 12, 255], [160, 150, 20], [0, 163, 255],
        [140, 140, 140], [250, 10, 15], [20, 255, 0], [31, 255, 0],
        [255, 31, 0], [255, 224, 0], [153, 255, 0], [0, 0, 255],
        [255, 71, 0], [0, 235, 255], [0, 173, 255], [31, 0, 255],
        [11, 200, 200], [255, 82, 0], [0, 255, 245], [0, 61, 255],
        [0, 255, 112], [0, 255, 133], [255, 0, 0], [255, 163, 0],
        [255, 102, 0], [194, 255, 0], [0, 143, 255], [51, 255, 0],
        [0, 82, 255], [0, 255, 41], [0, 255, 173], [10, 0, 255],
        [173, 255, 0], [0, 255, 153], [255, 92, 0], [255, 0, 255],
        [255, 0, 245], [255, 0, 102], [255, 173, 0], [255, 0, 20],
        [255, 184, 184], [0, 31, 255], [0, 255, 61], [0, 71, 255],
        [255, 0, 204], [0, 255, 194], [0, 255, 82], [0, 10, 255],
        [0, 112, 255], [51, 0, 255], [0, 194, 255], [0, 122, 255],
        [0, 255, 163], [255, 153, 0], [0, 255, 10], [255, 112, 0],
        [143, 255, 0], [82, 0, 255], [163, 255, 0], [255, 235, 0],
        [8, 184, 170], [133, 0, 255], [0, 255, 92], [184, 0, 255],
        [255, 0, 31], [0, 184, 255], [0, 214, 255], [255, 0, 112],
        [92, 255, 0], [0, 224, 255], [112, 224, 255], [70, 184, 160],
        [163, 0, 255], [153, 0, 255], [71, 255, 0], [255, 0, 163],
        [255, 204, 0], [255, 0, 143], [0, 255, 235], [133, 255, 0],
        [255, 0, 235], [245, 0, 255], [255, 0, 122], [255, 245, 0],
        [10, 190, 212], [214, 255, 0], [0, 204, 255], [20, 0, 255],
        [255, 255, 0], [0, 153, 255], [0, 41, 255], [0, 255, 204],
        [41, 0, 255], [41, 255, 0], [173, 0, 255], [0, 245, 255],
        [71, 0, 255], [122, 0, 255], [0, 255, 184], [0, 92, 255],
        [184, 255, 0], [0, 133, 255], [255, 214, 0], [25, 194, 194],
        [102, 255, 0], [92, 0, 255],
    ],
    dtype=np.uint8,
)

_IMG_MEAN = np.float64([[123.675, 116.28, 103.53]])
_IMG_STDINV = 1.0 / np.float64([[58.395, 57.12, 57.375]])


class ConvModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0, inplace: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activate = nn.ReLU(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.bn(self.conv(x)))


class PPM(nn.ModuleList):
    def __init__(self, pool_scales: tuple[int, ...], in_channels: int, channels: int, align_corners: bool = False):
        super().__init__()
        self.align_corners = align_corners
        for scale in pool_scales:
            self.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    ConvModule(in_channels, channels, 1),
                )
            )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        size = x.shape[2:]
        return [
            F.interpolate(ppm(x), size=size, mode="bilinear", align_corners=self.align_corners)
            for ppm in self
        ]


class UPerHead(nn.Module):
    def __init__(
        self,
        in_channels: tuple[int, ...] = (64, 128, 320, 512),
        channels: int = 512,
        num_classes: int = 150,
        pool_scales: tuple[int, ...] = (1, 2, 3, 6),
        dropout_ratio: float = 0.1,
        align_corners: bool = False,
    ):
        super().__init__()
        self.align_corners = align_corners
        self.psp_modules = PPM(pool_scales, in_channels[-1], channels, align_corners=align_corners)
        self.bottleneck = ConvModule(in_channels[-1] + len(pool_scales) * channels, channels, 3, padding=1)
        self.lateral_convs = nn.ModuleList(
            [ConvModule(c, channels, 1, inplace=False) for c in in_channels[:-1]]
        )
        self.fpn_convs = nn.ModuleList(
            [ConvModule(channels, channels, 3, padding=1, inplace=False) for _ in in_channels[:-1]]
        )
        self.fpn_bottleneck = ConvModule(len(in_channels) * channels, channels, 3, padding=1)
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else None

    def forward(self, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
        laterals = [conv(inputs[i]) for i, conv in enumerate(self.lateral_convs)]
        x = inputs[-1]
        psp_out = self.bottleneck(torch.cat([x, *self.psp_modules(x)], dim=1))
        laterals.append(psp_out)

        used_levels = len(laterals)
        for i in range(used_levels - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode="bilinear", align_corners=self.align_corners
            )

        fpn_outs = [self.fpn_convs[i](laterals[i]) for i in range(used_levels - 1)]
        fpn_outs.append(laterals[-1])

        target_size = fpn_outs[0].shape[2:]
        for i in range(used_levels - 1, 0, -1):
            fpn_outs[i] = F.interpolate(
                fpn_outs[i], size=target_size, mode="bilinear", align_corners=self.align_corners
            )

        out = self.fpn_bottleneck(torch.cat(fpn_outs, dim=1))
        if self.dropout is not None:
            out = self.dropout(out)
        return self.conv_seg(out)


class UPerNetSegmentor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = UniFormer(
            embed_dim=[64, 128, 320, 512],
            layers=[3, 4, 8, 3],
            head_dim=64,
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.25,
            windows=False,
            hybrid=False,
        )
        self.decode_head = UPerHead(
            in_channels=(64, 128, 320, 512),
            channels=512,
            num_classes=150,
            pool_scales=(1, 2, 3, 6),
            dropout_ratio=0.1,
            align_corners=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        logits = self.decode_head(feats)
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)


def init_uniformer_segmentor(checkpoint_path: str, device: torch.device | str) -> UPerNetSegmentor:
    model = UPerNetSegmentor()
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        import argparse
        import collections
        import pathlib

        safe_types = [collections.OrderedDict, argparse.Namespace, pathlib.PosixPath, pathlib.WindowsPath, np.dtype]
        for attr in ("_core", "core"):
            ma = getattr(getattr(np, attr, None), "multiarray", None)
            if ma is not None and hasattr(ma, "scalar"):
                safe_types.append(ma.scalar)
        with torch.serialization.safe_globals(safe_types):
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    filtered = {k: v for k, v in state_dict.items() if not k.startswith("auxiliary_head.")}
    model.load_state_dict(filtered, strict=True)
    model.to(device)
    model.eval()
    return model


def inference_uniformer(model: UPerNetSegmentor, img: np.ndarray) -> np.ndarray:
    ori_h, ori_w = img.shape[:2]
    scale = min(2048.0 / max(ori_h, ori_w), 512.0 / min(ori_h, ori_w))
    new_w = int(ori_w * scale + 0.5)
    new_h = int(ori_h * scale + 0.5)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Match mmcv.imnormalize_(..., to_rgb=True) channel swap and float64 subtract/multiply.
    normed = resized.astype(np.float32)
    cv2.cvtColor(normed, cv2.COLOR_BGR2RGB, normed)
    cv2.subtract(normed, _IMG_MEAN, normed)
    cv2.multiply(normed, _IMG_STDINV, normed)

    device = next(model.parameters()).device
    tensor = torch.from_numpy(normed.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        logits = F.interpolate(logits, size=(ori_h, ori_w), mode="bilinear", align_corners=False)
        seg = F.softmax(logits, dim=1).argmax(dim=1)[0].cpu().numpy()
    return ADE_PALETTE[seg]
