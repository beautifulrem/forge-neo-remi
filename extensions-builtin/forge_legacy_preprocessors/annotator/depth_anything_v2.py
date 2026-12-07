import os

import torch
from safetensors.torch import load_file

from .annotator_path import models_path
from .depth_anything import _DepthAnythingBase, _make_transform


class DepthAnythingV2Detector(_DepthAnythingBase):
    """https://github.com/MackinationsAi/Upgraded-Depth-Anything-V2"""

    model_dir = os.path.join(models_path, "depth_anything_v2")

    def __init__(self, device: torch.device):
        from depth_anything_v2.dpt import DepthAnythingV2
        from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize

        super().__init__(
            device,
            DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]),
            _make_transform(Resize, NormalizeImage, PrepareForNet),
            "depth_anything_v2_vitl.safetensors",
            "CONTROLNET_DEPTH_ANYTHING_V2_MODEL_URL",
            "https://huggingface.co/MackinationsAi/Depth-Anything-V2_Safetensors/resolve/main/depth_anything_v2_vitl.safetensors",
            load_file,
        )
