import logging
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.nn import functional as F

Image = np.ndarray
Boxes = torch.Tensor
IntTupleBox = Tuple[int, int, int, int]


class MatrixVisualizer:
    """Base visualizer for matrix data."""

    def __init__(
        self,
        inplace=True,
        cmap=cv2.COLORMAP_PARULA,
        val_scale=1.0,
        alpha=0.7,
        interp_method_matrix=cv2.INTER_LINEAR,
        interp_method_mask=cv2.INTER_NEAREST,
    ):
        self.inplace = inplace
        self.cmap = cmap
        self.val_scale = val_scale
        self.alpha = alpha
        self.interp_method_matrix = interp_method_matrix
        self.interp_method_mask = interp_method_mask

    def visualize(self, image_bgr, mask, matrix, bbox_xywh):
        assert image_bgr.ndim == 3 and image_bgr.shape[2] == 3 and image_bgr.dtype == np.uint8
        assert matrix.ndim == 2 and mask.ndim == 2 and mask.dtype == np.uint8
        image_target_bgr = image_bgr if self.inplace else image_bgr * 0
        x, y, w, h = (int(v) for v in bbox_xywh)
        if w <= 0 or h <= 0:
            return image_bgr
        if (w, h) != (mask.shape[1], mask.shape[0]):
            mask = cv2.resize(mask, (w, h), self.interp_method_mask)
        if (w, h) != (matrix.shape[1], matrix.shape[0]):
            matrix = cv2.resize(matrix, (w, h), self.interp_method_matrix)
        mask_bg = np.tile((mask == 0)[:, :, np.newaxis], [1, 1, 3])
        matrix_scaled = matrix.astype(np.float32) * self.val_scale
        _EPSILON = 1e-6
        if np.any(matrix_scaled > 255 + _EPSILON):
            logging.getLogger(__name__).warning(
                f"Matrix has values > {255 + _EPSILON} after scaling, clipping to [0..255]"
            )
        matrix_vis = cv2.applyColorMap(matrix_scaled.clip(0, 255).astype(np.uint8), self.cmap)
        roi = image_target_bgr[y : y + h, x : x + w, :]
        matrix_vis[mask_bg] = roi[mask_bg]
        image_target_bgr[y : y + h, x : x + w, :] = roi * (1.0 - self.alpha) + matrix_vis * self.alpha
        return image_target_bgr.astype(np.uint8)


class DensePoseMaskedColormapResultsVisualizer:
    def __init__(
        self,
        data_extractor,
        segm_extractor,
        inplace=True,
        cmap=cv2.COLORMAP_PARULA,
        alpha=0.7,
        val_scale=1.0,
        **kwargs,
    ):
        self.mask_visualizer = MatrixVisualizer(inplace=inplace, cmap=cmap, val_scale=val_scale, alpha=alpha)
        self.data_extractor = data_extractor
        self.segm_extractor = segm_extractor

    def visualize(self, image_bgr: Image, results) -> Image:
        for boxes_xywh, labels, uv in results:
            iuv_arr = torch.cat((labels[None].type(torch.float32), uv * 255.0)).type(torch.uint8).cpu().numpy()
            matrix = self.data_extractor(iuv_arr)
            segm = self.segm_extractor(iuv_arr)
            mask = np.zeros(matrix.shape, dtype=np.uint8)
            mask[segm > 0] = 1
            self.mask_visualizer.visualize(image_bgr, mask, matrix, boxes_xywh)
        return image_bgr


def _extract_i_from_iuvarr(iuv_arr):
    return iuv_arr[0, :, :]


def _xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    out = boxes.clone()
    out[:, 2] -= out[:, 0]
    out[:, 3] -= out[:, 1]
    return out


def densepose_chart_predictor_output_to_result_with_confidences(boxes: Boxes, coarse_segm, fine_segm, u, v):
    x, y, w, h = _xyxy_to_xywh(boxes)[0].long().tolist()
    box_xywh = (x, y, w, h)
    labels = resample_fine_and_coarse_segm_tensors_to_bbox(fine_segm, coarse_segm, box_xywh).squeeze(0)
    uv = resample_uv_tensors_to_bbox(u, v, labels, box_xywh)
    return box_xywh, labels, uv


def resample_fine_and_coarse_segm_tensors_to_bbox(
    fine_segm: torch.Tensor, coarse_segm: torch.Tensor, box_xywh_abs: IntTupleBox
):
    """Resample fine and coarse segmentation tensors to the given bounding box."""
    _, _, w, h = box_xywh_abs
    w, h = max(int(w), 1), max(int(h), 1)
    coarse_segm_bbox = F.interpolate(coarse_segm, (h, w), mode="bilinear", align_corners=False).argmax(dim=1)
    return (
        F.interpolate(fine_segm, (h, w), mode="bilinear", align_corners=False).argmax(dim=1)
        * (coarse_segm_bbox > 0).long()
    )


def resample_uv_tensors_to_bbox(
    u: torch.Tensor, v: torch.Tensor, labels: torch.Tensor, box_xywh_abs: IntTupleBox
) -> torch.Tensor:
    """Resample U and V coordinate estimates for the given bounding box."""
    _, _, w, h = box_xywh_abs
    w, h = max(int(w), 1), max(int(h), 1)
    u_bbox = F.interpolate(u, (h, w), mode="bilinear", align_corners=False)
    v_bbox = F.interpolate(v, (h, w), mode="bilinear", align_corners=False)
    uv = torch.zeros([2, h, w], dtype=torch.float32, device=u.device)
    for part_id in range(1, u_bbox.size(1)):
        mask = labels == part_id
        uv[0][mask] = u_bbox[0, part_id][mask]
        uv[1][mask] = v_bbox[0, part_id][mask]
    return uv
