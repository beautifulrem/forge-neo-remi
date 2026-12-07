import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import Compose

from .annotator_path import models_path
from .util import load_model


def _make_transform(resize_cls, normalize_cls, prepare_cls):
    return Compose(
        [
            resize_cls(
                width=518,
                height=518,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method="lower_bound",
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            normalize_cls(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            prepare_cls(),
        ]
    )


class _DepthAnythingBase:
    def __init__(self, device: torch.device, model, transform, filename: str, env_var: str, default_url: str, loader):
        self.device = device
        self.model = model.to(device).eval()
        self._transform = transform
        model_path = load_model(filename, remote_url=os.environ.get(env_var, default_url), model_dir=self.model_dir)
        self.model.load_state_dict(loader(model_path))

    def __call__(self, image: np.ndarray, colored: bool = True) -> np.ndarray:
        self.model.to(self.device)
        h, w = image.shape[:2]
        inp = self._transform({"image": cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0})["image"]
        tensor = torch.from_numpy(inp).unsqueeze(0).to(self.device)
        with torch.no_grad():
            depth = self.model(tensor)
        depth = F.interpolate(depth[None], (h, w), mode="bilinear", align_corners=False)[0, 0]
        depth = ((depth - depth.min()) / (depth.max() - depth.min()) * 255.0).cpu().numpy().astype(np.uint8)
        return cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)[:, :, ::-1] if colored else depth

    def unload_model(self):
        self.model.to("cpu")


class DepthAnythingDetector(_DepthAnythingBase):
    """https://github.com/LiheYoung/Depth-Anything"""

    model_dir = os.path.join(models_path, "depth_anything")

    def __init__(self, device: torch.device):
        from depth_anything.dpt import DPT_DINOv2
        from depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize

        super().__init__(
            device,
            DPT_DINOv2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024], localhub=False),
            _make_transform(Resize, NormalizeImage, PrepareForNet),
            "depth_anything_vitl14.pth",
            "CONTROLNET_DEPTH_ANYTHING_MODEL_URL",
            "https://huggingface.co/spaces/LiheYoung/Depth-Anything/resolve/main/checkpoints/depth_anything_vitl14.pth",
            torch.load,
        )
