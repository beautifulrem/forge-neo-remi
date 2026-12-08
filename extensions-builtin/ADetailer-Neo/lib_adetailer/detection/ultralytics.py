import os
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

import cv2
from PIL import Image

from modules.shared import opts

from ..utils import ensure_pil_image
from .common import PredictOutput, create_mask_from_bbox

_SCREW_YOLO_LOCK = threading.Lock()
_SUPPRESSED_THREADS: dict[int, int] = {}
_ORIG_MAKEDIRS = None
_ORIG_MKDIR = None


def _guarded_makedirs(*args, **kwargs):
    if threading.get_ident() in _SUPPRESSED_THREADS:
        return None
    return _ORIG_MAKEDIRS(*args, **kwargs)


def _guarded_mkdir(*args, **kwargs):
    if threading.get_ident() in _SUPPRESSED_THREADS:
        return None
    return _ORIG_MKDIR(*args, **kwargs)


@contextmanager
def screw_yolo():
    # Suppress Ultralytics' directory creation on this thread only without
    # breaking concurrent threads (uploads, gallery, SQLite).
    global _ORIG_MAKEDIRS, _ORIG_MKDIR
    tid = threading.get_ident()
    with _SCREW_YOLO_LOCK:
        if not _SUPPRESSED_THREADS:
            _ORIG_MAKEDIRS = os.makedirs
            _ORIG_MKDIR = os.mkdir
            os.makedirs = _guarded_makedirs
            os.mkdir = _guarded_mkdir
        _SUPPRESSED_THREADS[tid] = _SUPPRESSED_THREADS.get(tid, 0) + 1

    try:
        yield
    finally:  # a failed prediction must not leave os.makedirs patched
        with _SCREW_YOLO_LOCK:
            remaining = _SUPPRESSED_THREADS.get(tid, 1) - 1
            if remaining <= 0:
                _SUPPRESSED_THREADS.pop(tid, None)
            else:
                _SUPPRESSED_THREADS[tid] = remaining
            if not _SUPPRESSED_THREADS:
                os.makedirs = _ORIG_MAKEDIRS
                os.mkdir = _ORIG_MKDIR
                _ORIG_MAKEDIRS = None
                _ORIG_MKDIR = None


def ultralytics_predict(
    model_path: os.PathLike,
    image: Image.Image,
    confidence: float = 0.3,
    device: str = "",
    classes: str = "",
) -> PredictOutput:
    from ultralytics import YOLO

    model = YOLO(model_path)

    if bool(classes) and "-world" in str(model_path):
        if parsed := [c.strip() for c in classes.split(",") if c.strip()]:
            model.set_classes(parsed)

    with screw_yolo():
        pred = model(
            image,
            conf=confidence,
            device=device,
            imgsz=1024 if getattr(opts, "ad_hd_yolo", False) else 640,
        )

    bboxes = pred[0].boxes.xyxy.cpu().numpy()
    if bboxes.size == 0:
        return PredictOutput()

    bboxes = bboxes.tolist()

    if pred[0].masks is None:
        masks = create_mask_from_bbox(bboxes, image.size)
    else:
        masks = mask_to_pil(pred[0].masks.data, image.size)

    confidences = pred[0].boxes.conf.cpu().numpy().tolist()

    preview = pred[0].plot()
    preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
    preview = Image.fromarray(preview)

    return PredictOutput(
        bboxes=bboxes,
        masks=masks,
        confidences=confidences,
        preview=preview,
    )


def mask_to_pil(masks: "torch.Tensor", shape: tuple[int, int]) -> list[Image.Image]:
    masks = masks.float()
    n = masks.shape[0]
    return [ensure_pil_image(masks[i], mode="L").resize(shape) for i in range(n)]
