from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TypeVar, Union
from unittest.mock import patch

import rich
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from modules import shared

if TYPE_CHECKING:
    import numpy as np
    import torch

    from modules.processing import StableDiffusionProcessing

NUM = TypeVar("NUM", int, float)


def print(msg: str):
    rich.print(f"[ADetailer]: {msg}")


def ensure_pil_image(image: Union[Image.Image, "np.ndarray", "torch.Tensor"], mode: str = "RGB") -> Image.Image:
    if not isinstance(image, Image.Image):
        image = to_pil_image(image)
    return image.convert(mode) if image.mode != mode else image


@contextmanager
def pause_total_tqdm():
    with patch.dict(shared.opts.data, {"multiple_tqdm": False}, clear=False):
        yield


@contextmanager
def preserve_prompts(p: "StableDiffusionProcessing"):
    all_pt, all_np = p.all_prompts.copy(), p.all_negative_prompts.copy()
    try:
        yield
    finally:
        p.all_prompts, p.all_negative_prompts = all_pt, all_np


def copy_extra_params(extra_params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in extra_params.items() if not callable(v)}


def need_call_process(p: "StableDiffusionProcessing") -> bool:
    return p.scripts is not None and p.batch_index == p.batch_size - 1


def need_call_postprocess(p: "StableDiffusionProcessing") -> bool:
    return p.scripts is not None and p.batch_index == 0


def is_img2img_inpaint(p: "StableDiffusionProcessing") -> bool:
    return getattr(p, "image_mask", None) is not None


def is_inpaint_only_masked(p: "StableDiffusionProcessing") -> bool:
    return getattr(p, "inpaint_full_res", False)


def is_skip_img2img(p: "StableDiffusionProcessing") -> bool:
    return getattr(p, "_ad_skip_img2img", False)


def get_i(p: "StableDiffusionProcessing") -> int:
    return p.iteration * p.batch_size + p.batch_index
