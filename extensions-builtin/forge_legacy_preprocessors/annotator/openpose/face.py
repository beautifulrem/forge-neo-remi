import logging

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import Conv2d, MaxPool2d, Module, ReLU, init

from . import util

_BACKBONE_CONVS = (
    ("conv1_1", 3, 64),
    ("conv1_2", 64, 64),
    ("conv2_1", 64, 128),
    ("conv2_2", 128, 128),
    ("conv3_1", 128, 256),
    ("conv3_2", 256, 256),
    ("conv3_3", 256, 256),
    ("conv3_4", 256, 256),
    ("conv4_1", 256, 512),
    ("conv4_2", 512, 512),
    ("conv4_3", 512, 512),
    ("conv4_4", 512, 512),
    ("conv5_1", 512, 512),
    ("conv5_2", 512, 512),
    ("conv5_3_CPM", 512, 128),
)
_POOL_AFTER = {"conv1_2", "conv2_2", "conv3_4"}
_STAGE_CONVS = (
    (1, 199, 128, 7, 3),
    (2, 128, 128, 7, 3),
    (3, 128, 128, 7, 3),
    (4, 128, 128, 7, 3),
    (5, 128, 128, 7, 3),
    (6, 128, 128, 1, 0),
    (7, 128, 71, 1, 0),
)


class FaceNet(Module):
    """Model the cascading heatmaps."""

    def __init__(self):
        super().__init__()
        self.relu = ReLU()
        self.max_pooling_2d = MaxPool2d(kernel_size=2, stride=2)
        for name, cin, cout in _BACKBONE_CONVS:
            setattr(self, name, Conv2d(cin, cout, kernel_size=3, stride=1, padding=1))

        # stage1
        self.conv6_1_CPM = Conv2d(128, 512, kernel_size=1, stride=1, padding=0)
        self.conv6_2_CPM = Conv2d(512, 71, kernel_size=1, stride=1, padding=0)

        # stages 2-6
        for stage in range(2, 7):
            for idx, cin, cout, k, p in _STAGE_CONVS:
                setattr(self, f"Mconv{idx}_stage{stage}", Conv2d(cin, cout, kernel_size=k, stride=1, padding=p))

        for m in self.modules():
            if isinstance(m, Conv2d):
                init.constant_(m.bias, 0)

    def forward(self, x):
        """Return a list of heatmaps."""
        h = x
        for name, _, _ in _BACKBONE_CONVS:
            h = self.relu(getattr(self, name)(h))
            if name in _POOL_AFTER:
                h = self.max_pooling_2d(h)
        feature_map = h

        h = self.conv6_2_CPM(self.relu(self.conv6_1_CPM(h)))
        heatmaps = [h]

        for stage in range(2, 7):
            h = torch.cat([h, feature_map], dim=1)
            for idx in range(1, 7):
                h = self.relu(getattr(self, f"Mconv{idx}_stage{stage}")(h))
            h = getattr(self, f"Mconv7_stage{stage}")(h)
            heatmaps.append(h)

        return heatmaps


LOG = logging.getLogger(__name__)

params = {
    "gaussian_sigma": 2.5,
    "inference_img_size": 736,  # 368, 736, 1312
    "heatmap_peak_thresh": 0.1,
    "crop_scale": 1.5,
    "line_indices": [
        [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6],
        [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 12], [12, 13],
        [13, 14], [14, 15], [15, 16],
        [17, 18], [18, 19], [19, 20], [20, 21],
        [22, 23], [23, 24], [24, 25], [25, 26],
        [27, 28], [28, 29], [29, 30],
        [31, 32], [32, 33], [33, 34], [34, 35],
        [36, 37], [37, 38], [38, 39], [39, 40], [40, 41], [41, 36],
        [42, 43], [43, 44], [44, 45], [45, 46], [46, 47], [47, 42],
        [48, 49], [49, 50], [50, 51], [51, 52], [52, 53], [53, 54],
        [54, 55], [55, 56], [56, 57], [57, 58], [58, 59], [59, 48],
        [60, 61], [61, 62], [62, 63], [63, 64], [64, 65], [65, 66],
        [66, 67], [67, 60],
    ],
}


class Face:
    """The OpenPose face landmark detector model."""

    def __init__(self, face_model_path, inference_size=None, gaussian_sigma=None, heatmap_peak_thresh=None):
        self.inference_size = inference_size or params["inference_img_size"]
        self.sigma = gaussian_sigma or params["gaussian_sigma"]
        self.threshold = heatmap_peak_thresh or params["heatmap_peak_thresh"]
        self.model = FaceNet()
        self.model.load_state_dict(torch.load(face_model_path))
        self.model.eval()

    def __call__(self, face_img):
        H, W, _ = face_img.shape
        x_data = torch.from_numpy(util.smart_resize(face_img, (384, 384))).permute([2, 0, 1]) / 256.0 - 0.5
        x_data = x_data.to(self.cn_device)
        with torch.no_grad():
            hs = self.model(x_data[None, ...])
            heatmaps = F.interpolate(hs[-1], (H, W), mode="bilinear", align_corners=True).cpu().numpy()[0]
        return heatmaps

    def compute_peaks_from_heatmaps(self, heatmaps):
        all_peaks = []
        for part in range(heatmaps.shape[0]):
            map_ori = heatmaps[part].copy()
            binary = np.ascontiguousarray(map_ori > 0.05, dtype=np.uint8)
            if np.sum(binary) == 0:
                continue
            positions = np.where(binary > 0.5)
            mi = np.argmax(map_ori[positions])
            all_peaks.append([positions[1][mi], positions[0][mi]])
        return np.array(all_peaks)
