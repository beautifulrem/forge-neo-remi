"""Shared InsightFace AntelopeV2 model download, FaceAnalysis loader, and multi-scale detection."""

from __future__ import annotations

import os

ANTELOPEV2_FILES: tuple[tuple[str, str], ...] = (
    ("1k3d68.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/1k3d68.onnx"),
    ("2d106det.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/2d106det.onnx"),
    ("genderage.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/genderage.onnx"),
    ("glintr100.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/glintr100.onnx"),
    ("scrfd_10g_bnkps.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/scrfd_10g_bnkps.onnx"),
)


def ensure_antelopev2(insightface_dir: str | os.PathLike) -> str:
    """Download missing AntelopeV2 ONNX files into ``<insightface_dir>/models/antelopev2``."""
    from modules.modelloader import load_file_from_url

    model_root = os.path.join(insightface_dir, "models", "antelopev2")
    os.makedirs(model_root, exist_ok=True)
    for local_file, url in ANTELOPEV2_FILES:
        if not os.path.exists(os.path.join(model_root, local_file)):
            load_file_from_url(url, model_dir=model_root)
    return model_root


def load_face_analysis(
    name: str,
    root: str | os.PathLike,
    providers: list[str] | tuple[str, ...],
    *,
    det_size: tuple[int, int] = (640, 640),
):
    """Instantiate and prepare an InsightFace ``FaceAnalysis`` model."""
    from insightface.app import FaceAnalysis

    if name == "antelopev2":
        ensure_antelopev2(root)
    model = FaceAnalysis(name=name, root=str(root), providers=list(providers))
    model.prepare(ctx_id=0, det_size=det_size)
    return model


def detect_face_multiscale(insightface, image, *, sizes=range(640, 128, -64)):
    """Run InsightFace detection, stepping down ``det_model.input_size`` until a face is found."""
    for dim in sizes:
        size = (dim, dim)
        insightface.det_model.input_size = size
        faces = insightface.get(image)
        if faces:
            if 640 not in size:
                print(f"\033[33mINFO: InsightFace detection resolution lowered to {size}.\033[0m")
            return faces[0]
    raise Exception("InsightFace: No face detected.")
