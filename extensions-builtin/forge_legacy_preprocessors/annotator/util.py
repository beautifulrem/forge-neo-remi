import numpy as np
import cv2
import os
import threading

_SAFE_LOAD_LOCK = threading.Lock()


def safe_torch_load(path: str):
    """Load a PyTorch checkpoint strictly with ``weights_only=True``.

    Retries once with an explicit minimal metadata allowlist (e.g. legacy
    OneFormer/UniFormer checkpoints containing NumPy scalars or pathlib
    objects) without ever removing pre-existing entries from PyTorch's
    process-wide safe globals.
    """
    import argparse
    import codecs
    import collections
    import pathlib
    import pickle
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except (pickle.UnpicklingError, RuntimeError):
        candidates: list = [
            collections.OrderedDict,
            argparse.Namespace,
            pathlib.PosixPath,
            (pathlib.PosixPath, "pathlib.PosixPath"),
            pathlib.WindowsPath,
            (pathlib.WindowsPath, "pathlib.WindowsPath"),
            np.dtype,
            codecs.encode,
        ]
        multiarray = getattr(getattr(np, "_core", None), "multiarray", None)
        if multiarray is not None and hasattr(multiarray, "scalar"):
            candidates.append(multiarray.scalar)
            candidates.append((multiarray.scalar, "numpy.core.multiarray.scalar"))
        dtypes_mod = getattr(np, "dtypes", None)
        if dtypes_mod is not None:
            for name in ("Float32DType", "Float64DType", "Int32DType", "Int64DType", "UInt8DType", "BoolDType"):
                dt = getattr(dtypes_mod, name, None)
                if dt is not None:
                    candidates.append(dt)
        with _SAFE_LOAD_LOCK:
            existing = set(torch.serialization.get_safe_globals())
            extra = [item for item in candidates if item not in existing]
            with torch.serialization.safe_globals(extra):
                return torch.load(path, map_location="cpu", weights_only=True)


def load_model(filename: str, remote_url: str, model_dir: str) -> str:
    """
    Load the model from the specified filename and remote URL if it doesn't exist locally.

    Args:
        filename (str): The filename of the model.
        remote_url (str): The remote URL of the model.
    """
    local_path = os.path.join(model_dir, filename)
    if not os.path.exists(local_path):
        from modules.modelloader import load_file_from_url

        load_file_from_url(remote_url, model_dir=model_dir)
    return local_path


def resolve_checkpoint(filename: str, remote_url: str, model_dir: str, old_modeldir: str | None = None) -> str:
    """Return existing legacy ``old_modeldir`` checkpoint or download into ``model_dir``."""
    if old_modeldir is not None:
        old_path = os.path.join(old_modeldir, filename)
        if os.path.exists(old_path):
            return old_path
    return load_model(filename, remote_url, model_dir)


def strip_module_prefix(state_dict: dict) -> dict:
    """Strip ``module.`` DataParallel prefixes from checkpoint keys."""
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def load_opencv_onnx_net(onnx_path: str):
    """Load an ONNX network on OpenCV DNN CPU backend."""
    net = cv2.dnn.readNetFromONNX(onnx_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


class AnnotatorModelMixin:
    """Shared lazy-load / CPU-unload lifecycle for single-model annotators."""

    def __init__(self):
        from modules import devices

        self.model = None
        self.device = devices.get_device_for("controlnet")

    def ensure_loaded(self, *args, **kwargs):
        if self.model is None:
            self.load_model(*args, **kwargs)
        self.model.to(self.device)

    def unload_model(self):
        if self.model is not None:
            self.model.cpu()


from modules_forge.utils import HWC3  # noqa: F401


def make_noise_disk(H, W, C, F):
    noise = np.random.uniform(low=0, high=1, size=((H // F) + 2, (W // F) + 2, C))
    noise = cv2.resize(noise, (W + 2 * F, H + 2 * F), interpolation=cv2.INTER_CUBIC)
    noise = noise[F: F + H, F: F + W]
    noise -= np.min(noise)
    noise /= np.max(noise)
    if C == 1:
        noise = noise[:, :, None]
    return noise


def nms(x, t, s):
    x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)

    f1 = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=np.uint8)
    f2 = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=np.uint8)
    f3 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.uint8)
    f4 = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.uint8)

    y = np.zeros_like(x)

    for f in [f1, f2, f3, f4]:
        np.putmask(y, cv2.dilate(x, kernel=f) == x, x)

    z = np.zeros_like(y, dtype=np.uint8)
    z[y > t] = 255
    return z


def min_max_norm(x):
    x -= np.min(x)
    x /= np.maximum(np.max(x), 1e-5)
    return x


def safe_step(x, step=2):
    y = x.astype(np.float32) * float(step + 1)
    y = y.astype(np.int32).astype(np.float32) / float(step)
    return y


# Standard 150-class ADE20K RGB palette (shared by UniFormer and OneFormer ADE20K).
ADE_PALETTE = np.array(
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
