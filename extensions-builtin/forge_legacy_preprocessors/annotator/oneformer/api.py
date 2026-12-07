"""Standalone HuggingFace Transformers loader for OneFormer Swin-L checkpoints.

Loads existing Detectron2/SHI-Labs ``.pth`` checkpoints directly into
``transformers.OneFormerForUniversalSegmentation`` without vendored detectron2,
pycocotools, fvcore, ftfy, or the 1.36 MB BPE vocabulary file.
"""

from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import OneFormerConfig, OneFormerForUniversalSegmentation, SwinConfig

# Precomputed CLIP BPE token IDs for "The task is semantic" padded to task_seq_len=77.
_SEMANTIC_TASK_TOKENS = [49406, 518, 10549, 533, 29119, 1550, 49407] + [0] * 70
_PIXEL_MEAN = (123.675, 116.280, 103.530)
_PIXEL_STD = (58.395, 57.120, 57.375)

COCO_PALETTE = np.array(
    [
        [220, 20, 60], [119, 11, 32], [0, 0, 142], [0, 0, 230], [106, 0, 228], [0, 60, 100],
        [0, 80, 100], [0, 0, 70], [0, 0, 192], [250, 170, 30], [100, 170, 30], [220, 220, 0],
        [175, 116, 175], [250, 0, 30], [165, 42, 42], [255, 77, 255], [0, 226, 252], [182, 182, 255],
        [0, 82, 0], [120, 166, 157], [110, 76, 0], [174, 57, 255], [199, 100, 0], [72, 0, 118],
        [255, 179, 240], [0, 125, 92], [209, 0, 151], [188, 208, 182], [0, 220, 176], [255, 99, 164],
        [92, 0, 73], [133, 129, 255], [78, 180, 255], [0, 228, 0], [174, 255, 243], [45, 89, 255],
        [134, 134, 103], [145, 148, 174], [255, 208, 186], [197, 226, 255], [171, 134, 1], [109, 63, 54],
        [207, 138, 255], [151, 0, 95], [9, 80, 61], [84, 105, 51], [74, 65, 105], [166, 196, 102],
        [208, 195, 210], [255, 109, 65], [0, 143, 149], [179, 0, 194], [209, 99, 106], [5, 121, 0],
        [227, 255, 205], [147, 186, 208], [153, 69, 1], [3, 95, 161], [163, 255, 0], [119, 0, 170],
        [0, 182, 199], [0, 165, 120], [183, 130, 88], [95, 32, 0], [130, 114, 135], [110, 129, 133],
        [166, 74, 118], [219, 142, 185], [79, 210, 114], [178, 90, 62], [65, 70, 15], [127, 167, 115],
        [59, 105, 106], [142, 108, 45], [196, 172, 0], [95, 54, 80], [128, 76, 255], [201, 57, 1],
        [246, 0, 122], [191, 162, 208], [255, 255, 128], [147, 211, 203], [150, 100, 100], [168, 171, 172],
        [146, 112, 198], [210, 170, 100], [92, 136, 89], [218, 88, 184], [241, 129, 0], [217, 17, 255],
        [124, 74, 181], [70, 70, 70], [255, 228, 255], [154, 208, 0], [193, 0, 92], [76, 91, 113],
        [255, 180, 195], [106, 154, 176], [230, 150, 140], [60, 143, 255], [128, 64, 128], [92, 82, 55],
        [254, 212, 124], [73, 77, 174], [255, 160, 98], [255, 255, 255], [104, 84, 109], [169, 164, 131],
        [225, 199, 255], [137, 54, 74], [135, 158, 223], [7, 246, 231], [107, 255, 200], [58, 41, 149],
        [183, 121, 142], [255, 73, 97], [107, 142, 35], [190, 153, 153], [146, 139, 141], [70, 130, 180],
        [134, 199, 156], [209, 226, 140], [96, 36, 108], [96, 96, 96], [64, 170, 64], [152, 251, 152],
        [208, 229, 228], [206, 186, 171], [152, 161, 64], [116, 112, 0], [0, 114, 143], [102, 102, 156],
        [250, 141, 255],
    ],
    dtype=np.uint8,
)

ADE20K_PALETTE = np.array(
    [
        [120, 120, 120], [180, 120, 120], [6, 230, 230], [80, 50, 50], [4, 200, 3], [120, 120, 80],
        [140, 140, 140], [204, 5, 255], [230, 230, 230], [4, 250, 7], [224, 5, 255], [235, 255, 7],
        [150, 5, 61], [120, 120, 70], [8, 255, 51], [255, 6, 82], [143, 255, 140], [204, 255, 4],
        [255, 51, 7], [204, 70, 3], [0, 102, 200], [61, 230, 250], [255, 6, 51], [11, 102, 255],
        [255, 7, 71], [255, 9, 224], [9, 7, 230], [220, 220, 220], [255, 9, 92], [112, 9, 255],
        [8, 255, 214], [7, 255, 224], [255, 184, 6], [10, 255, 71], [255, 41, 10], [7, 255, 255],
        [224, 255, 8], [102, 8, 255], [255, 61, 6], [255, 194, 7], [255, 122, 8], [0, 255, 20],
        [255, 8, 41], [255, 5, 153], [6, 51, 255], [235, 12, 255], [160, 150, 20], [0, 163, 255],
        [140, 140, 140], [250, 10, 15], [20, 255, 0], [31, 255, 0], [255, 31, 0], [255, 224, 0],
        [153, 255, 0], [0, 0, 255], [255, 71, 0], [0, 235, 255], [0, 173, 255], [31, 0, 255],
        [11, 200, 200], [255, 82, 0], [0, 255, 245], [0, 61, 255], [0, 255, 112], [0, 255, 133],
        [255, 0, 0], [255, 163, 0], [255, 102, 0], [194, 255, 0], [0, 143, 255], [51, 255, 0],
        [0, 82, 255], [0, 255, 41], [0, 255, 173], [10, 0, 255], [173, 255, 0], [0, 255, 153],
        [255, 92, 0], [255, 0, 255], [255, 0, 245], [255, 0, 102], [255, 173, 0], [255, 0, 20],
        [255, 184, 184], [0, 31, 255], [0, 255, 61], [0, 71, 255], [255, 0, 204], [0, 255, 194],
        [0, 255, 82], [0, 10, 255], [0, 112, 255], [51, 0, 255], [0, 194, 255], [0, 122, 255],
        [0, 255, 163], [255, 153, 0], [0, 255, 10], [255, 112, 0], [143, 255, 0], [82, 0, 255],
        [163, 255, 0], [255, 235, 0], [8, 184, 170], [133, 0, 255], [0, 255, 92], [184, 0, 255],
        [255, 0, 31], [0, 184, 255], [0, 214, 255], [255, 0, 112], [92, 255, 0], [0, 224, 255],
        [112, 224, 255], [70, 184, 160], [163, 0, 255], [153, 0, 255], [71, 255, 0], [255, 0, 163],
        [255, 204, 0], [255, 0, 143], [0, 255, 235], [133, 255, 0], [255, 0, 235], [245, 0, 255],
        [255, 0, 122], [255, 245, 0], [10, 190, 212], [214, 255, 0], [0, 204, 255], [20, 0, 255],
        [255, 255, 0], [0, 153, 255], [0, 41, 255], [0, 255, 204], [41, 0, 255], [41, 255, 0],
        [173, 0, 255], [0, 245, 255], [71, 0, 255], [122, 0, 255], [0, 255, 184], [0, 92, 255],
        [184, 255, 0], [0, 133, 255], [255, 214, 0], [25, 194, 194], [102, 255, 0], [92, 0, 255],
    ],
    dtype=np.uint8,
)

PALETTES = {"coco": COCO_PALETTE, "ade20k": ADE20K_PALETTE}

_RE_SWIN_BLOCK = re.compile(r"^backbone\.layers\.(\d+)\.blocks\.(\d+)\.(.+)$")
_RE_SWIN_DOWN = re.compile(r"^backbone\.layers\.(\d+)\.downsample\.(.+)$")
_RE_SWIN_NORM = re.compile(r"^backbone\.norm(\d+)\.(.+)$")
_RE_PIX_ENC = re.compile(r"^sem_seg_head\.pixel_decoder\.transformer\.encoder\.layers\.(\d+)\.(.+)$")
_RE_DEC_CROSS = re.compile(r"^sem_seg_head\.predictor\.transformer_cross_attention_layers\.(\d+)\.(.+)$")
_RE_DEC_SELF = re.compile(r"^sem_seg_head\.predictor\.transformer_self_attention_layers\.(\d+)\.(.+)$")
_RE_DEC_FFN = re.compile(r"^sem_seg_head\.predictor\.transformer_ffn_layers\.(\d+)\.(.+)$")
_RE_MASK_EMBED = re.compile(r"^sem_seg_head\.predictor\.mask_embed\.layers\.(\d+)\.(.+)$")
_RE_TASK_MLP = re.compile(r"^task_mlp\.layers\.(\d+)\.(.+)$")

_SWIN_BLOCK_SIMPLE = {
    "norm1.weight": "layernorm_before.weight",
    "norm1.bias": "layernorm_before.bias",
    "norm2.weight": "layernorm_after.weight",
    "norm2.bias": "layernorm_after.bias",
    "attn.proj.weight": "attention.output.dense.weight",
    "attn.proj.bias": "attention.output.dense.bias",
    "attn.relative_position_bias_table": "attention.self.relative_position_bias_table",
    "attn.relative_position_index": "attention.self.relative_position_index",
    "mlp.fc1.weight": "intermediate.dense.weight",
    "mlp.fc1.bias": "intermediate.dense.bias",
    "mlp.fc2.weight": "output.dense.weight",
    "mlp.fc2.bias": "output.dense.bias",
}

_PIX_ENC_MAP = {
    "linear1.weight": "fc1.weight",
    "linear1.bias": "fc1.bias",
    "linear2.weight": "fc2.weight",
    "linear2.bias": "fc2.bias",
    "norm1.weight": "self_attn_layer_norm.weight",
    "norm1.bias": "self_attn_layer_norm.bias",
    "norm2.weight": "final_layer_norm.weight",
    "norm2.bias": "final_layer_norm.bias",
}


def remap_oneformer_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remap SHI-Labs/Detectron2 OneFormer Swin-L weights to HuggingFace keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith(("text_encoder.", "text_projector.", "prompt_ctx.")):
            continue
        if k.startswith("criterion."):
            out[k] = v
            continue

        if k.startswith("backbone.patch_embed.proj."):
            out["model.pixel_level_module.encoder.embeddings.patch_embeddings.projection." + k.rsplit(".", 1)[1]] = v
            continue
        if k.startswith("backbone.patch_embed.norm."):
            out["model.pixel_level_module.encoder.embeddings.norm." + k.rsplit(".", 1)[1]] = v
            continue
        if m := _RE_SWIN_NORM.match(k):
            stage = int(m.group(1)) + 1
            out[f"model.pixel_level_module.encoder.hidden_states_norms.stage{stage}.{m.group(2)}"] = v
            continue
        if m := _RE_SWIN_DOWN.match(k):
            out[f"model.pixel_level_module.encoder.encoder.layers.{m.group(1)}.downsample.{m.group(2)}"] = v
            continue
        if m := _RE_SWIN_BLOCK.match(k):
            layer, block, rest = m.group(1), m.group(2), m.group(3)
            prefix = f"model.pixel_level_module.encoder.encoder.layers.{layer}.blocks.{block}."
            if rest in ("attn.qkv.weight", "attn.qkv.bias"):
                suffix = rest.rsplit(".", 1)[1]
                q, kk, vv = v.chunk(3, dim=0)
                out[f"{prefix}attention.self.query.{suffix}"] = q
                out[f"{prefix}attention.self.key.{suffix}"] = kk
                out[f"{prefix}attention.self.value.{suffix}"] = vv
            elif rest in _SWIN_BLOCK_SIMPLE:
                out[prefix + _SWIN_BLOCK_SIMPLE[rest]] = v
            else:
                raise KeyError(f"Unmapped Swin block key: {k}")
            continue

        if k.startswith("sem_seg_head.pixel_decoder.input_proj."):
            rest = k[len("sem_seg_head.pixel_decoder.input_proj."):]
            out["model.pixel_level_module.decoder.input_projections." + rest] = v
            continue
        if k == "sem_seg_head.pixel_decoder.transformer.level_embed":
            out["model.pixel_level_module.decoder.level_embed"] = v
            continue
        if k.startswith("sem_seg_head.pixel_decoder.mask_features."):
            out["model.pixel_level_module.decoder.mask_projection." + k.rsplit(".", 1)[1]] = v
            continue
        if k.startswith("sem_seg_head.pixel_decoder.adapter_1."):
            rest = k[len("sem_seg_head.pixel_decoder.adapter_1."):]
            sub = "1." + rest[len("norm."):] if rest.startswith("norm.") else "0." + rest
            out["model.pixel_level_module.decoder.adapter_1." + sub] = v
            continue
        if k.startswith("sem_seg_head.pixel_decoder.layer_1."):
            rest = k[len("sem_seg_head.pixel_decoder.layer_1."):]
            sub = "1." + rest[len("norm."):] if rest.startswith("norm.") else "0." + rest
            out["model.pixel_level_module.decoder.layer_1." + sub] = v
            continue
        if m := _RE_PIX_ENC.match(k):
            idx, rest = m.group(1), m.group(2)
            out[f"model.pixel_level_module.decoder.encoder.layers.{idx}.{_PIX_ENC_MAP.get(rest, rest)}"] = v
            continue

        if k == "sem_seg_head.predictor.query_embed.weight":
            out["model.transformer_module.queries_embedder.weight"] = v
            continue
        if k == "sem_seg_head.predictor.level_embed.weight":
            out["model.transformer_module.level_embed.weight"] = v
            continue
        if k.startswith("sem_seg_head.predictor.class_input_proj."):
            out["model.transformer_module.decoder.query_input_projection." + k.rsplit(".", 1)[1]] = v
            continue
        if k.startswith("sem_seg_head.predictor.class_transformer."):
            rest = k[len("sem_seg_head.predictor.class_transformer."):]
            out["model.transformer_module.decoder.query_transformer." + rest] = v
            continue
        if k.startswith("sem_seg_head.predictor.decoder_norm."):
            out["model.transformer_module.decoder.decoder_norm." + k.rsplit(".", 1)[1]] = v
            continue
        if k.startswith("sem_seg_head.predictor.class_embed."):
            out["model.transformer_module.decoder.class_embed." + k.rsplit(".", 1)[1]] = v
            continue
        if m := _RE_MASK_EMBED.match(k):
            out[f"model.transformer_module.decoder.mask_embed.layers.{m.group(1)}.0.{m.group(2)}"] = v
            continue
        if m := _RE_DEC_CROSS.match(k):
            out[f"model.transformer_module.decoder.layers.{m.group(1)}.cross_attn.{m.group(2)}"] = v
            continue
        if m := _RE_DEC_FFN.match(k):
            out[f"model.transformer_module.decoder.layers.{m.group(1)}.ffn.{m.group(2)}"] = v
            continue
        if m := _RE_DEC_SELF.match(k):
            idx, rest = m.group(1), m.group(2)
            prefix = f"model.transformer_module.decoder.layers.{idx}.self_attn."
            if rest in ("self_attn.in_proj_weight", "self_attn.in_proj_bias"):
                suffix = "weight" if rest.endswith("weight") else "bias"
                q, kk, vv = v.chunk(3, dim=0)
                out[f"{prefix}self_attn.q_proj.{suffix}"] = q
                out[f"{prefix}self_attn.k_proj.{suffix}"] = kk
                out[f"{prefix}self_attn.v_proj.{suffix}"] = vv
            else:
                out[prefix + rest] = v
            continue

        if m := _RE_TASK_MLP.match(k):
            out[f"model.task_encoder.task_mlp.layers.{m.group(1)}.0.{m.group(2)}"] = v
            continue

        raise KeyError(f"Unmapped OneFormer key: {k}")
    return out


def make_oneformer_model(
    ckpt_path: str,
    *,
    num_labels: int,
    num_queries: int,
    device: torch.device | str,
) -> OneFormerForUniversalSegmentation:
    cfg = OneFormerConfig(
        backbone_config=SwinConfig(
            image_size=384,
            patch_size=4,
            num_channels=3,
            embed_dim=192,
            depths=[2, 2, 18, 2],
            num_heads=[6, 12, 24, 48],
            window_size=12,
            drop_path_rate=0.3,
            use_absolute_embeddings=False,
            out_features=["stage1", "stage2", "stage3", "stage4"],
        ),
        num_labels=num_labels,
        num_queries=num_queries,
        is_training=False,
        output_auxiliary_logits=False,
    )
    model = OneFormerForUniversalSegmentation(cfg)
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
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
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    raw_sd = raw.get("model", raw) if isinstance(raw, dict) else raw
    model.load_state_dict(remap_oneformer_state_dict(raw_sd), strict=True)
    model.eval()
    model.to(device)
    return model


def _resize_shortest_edge(img: np.ndarray, short_edge: int, max_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = short_edge / min(h, w)
    if h < w:
        newh, neww = float(short_edge), scale * w
    else:
        newh, neww = scale * h, float(short_edge)
    if max(newh, neww) > max_size:
        scale = max_size / max(newh, neww)
        newh *= scale
        neww *= scale
    newh = int(newh + 0.5)
    neww = int(neww + 0.5)
    return np.array(Image.fromarray(img).resize((neww, newh), Image.BILINEAR), copy=True)


def semantic_run(
    img: np.ndarray,
    model: OneFormerForUniversalSegmentation,
    *,
    short_edge: int,
    max_size: int,
    palette: np.ndarray,
) -> np.ndarray:
    """Run semantic-only OneFormer inference matching Detectron2 ResizeShortestEdge + sem_seg."""
    orig_h, orig_w = img.shape[:2]
    resized = _resize_shortest_edge(img, short_edge, max_size)
    new_h, new_w = resized.shape[:2]

    device = next(model.parameters()).device
    mean = torch.tensor(_PIXEL_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(_PIXEL_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    x = torch.from_numpy(np.ascontiguousarray(resized)).to(device=device, dtype=torch.float32)
    x = x.permute(2, 0, 1).unsqueeze(0)
    x = (x - mean) / std

    pad_h = (32 - new_h % 32) % 32
    pad_w = (32 - new_w % 32) % 32
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), value=0.0)

    task_inputs = torch.tensor([_SEMANTIC_TASK_TOKENS], device=device, dtype=torch.float32)

    with torch.no_grad():
        outputs = model(pixel_values=x, task_inputs=task_inputs)
        mask_cls = outputs.class_queries_logits[0]
        mask_pred = outputs.masks_queries_logits
        mask_pred = F.interpolate(mask_pred, size=(x.shape[-2], x.shape[-1]), mode="bilinear", align_corners=False)
        mask_pred = mask_pred[:, :, :new_h, :new_w]
        mask_pred = F.interpolate(mask_pred, size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0]
        mask_cls = F.softmax(mask_cls, dim=-1)[..., :-1]
        mask_pred = mask_pred.sigmoid()
        semseg = torch.einsum("qc,qhw->chw", mask_cls, mask_pred)
        sem_idx = semseg.argmax(dim=0).cpu().numpy()

    return palette[sem_idx]
