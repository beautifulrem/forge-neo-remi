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
