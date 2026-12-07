import importlib
import math
import os
from typing import Callable, Tuple, Union

import cv2
import numpy as np
import torch

from modules import devices
from modules_forge.utils import HWC3, resize_image_with_pad


def _load_slot(slot: str, module_name: str, attr: str, factory: Callable | None = None):
    g = globals()
    model = g.get(slot)
    if model is None:
        obj = getattr(importlib.import_module(module_name), attr)
        model = factory(obj) if factory is not None else obj
        g[slot] = model
    return model


def _unload_slot(slot: str, module_name: str | None = None, attr: str | None = None):
    model = globals().get(slot)
    if model is None:
        return
    if module_name is not None and attr is not None:
        getattr(importlib.import_module(module_name), attr)()
    else:
        model.unload_model()


def _run_padded(slot: str, module_name: str, attr: str, img, res=512, *, factory=None, invert_out: bool = False, call_args=(), call_kwargs=None):
    img, remove_pad = resize_image_with_pad(img, res)
    model = _load_slot(slot, module_name, attr, factory)
    result = model(img, *call_args, **(call_kwargs or {}))
    if invert_out:
        result = 255 - result
    return remove_pad(result), True


def _scribble_post(result):
    from annotator.util import nms

    result = nms(result, 127, 3.0)
    result = cv2.GaussianBlur(result, (0, 0), 3.0)
    result[result > 4] = 255
    result[result < 255] = 0
    return result, True


def scribble_xdog(img, res=512, thr_a=32, **kwargs):
    img, remove_pad = resize_image_with_pad(img, res)
    g1 = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.5)
    g2 = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 5.0)
    dog = (255 - np.min(g2 - g1, axis=2)).clip(0, 255).astype(np.uint8)
    result = np.zeros_like(img, dtype=np.uint8)
    result[2 * (255 - dog) > thr_a] = 255
    return remove_pad(result), True


def threshold(img, res=512, thr_a=127, **kwargs):
    img, remove_pad = resize_image_with_pad(img, res)
    result = np.zeros_like(img, dtype=np.uint8)
    result[np.min(img, axis=2) > thr_a] = 255
    return remove_pad(result), True


def invert(img, res=512, **kwargs):
    return 255 - HWC3(img), True


def lineart_standard(img, res=512, **kwargs):
    img, remove_pad = resize_image_with_pad(img, res)
    x = img.astype(np.float32)
    g = cv2.GaussianBlur(x, (0, 0), 6.0)
    intensity = np.min(g - x, axis=2).clip(0, 255)
    intensity /= max(16, np.median(intensity[intensity > 8]))
    intensity *= 127
    result = intensity.clip(0, 255).astype(np.uint8)
    return remove_pad(result), True


def blur_gaussian(img, res=512, thr_a=1.0, **kwargs):
    img, remove_pad = resize_image_with_pad(img, res)
    img = remove_pad(img)
    return cv2.GaussianBlur(img, (0, 0), float(thr_a)), True


model_hed = None
model_mediapipe_face = None
model_mlsd = None
model_depth_anything = None
model_depth_anything_v2 = None
model_midas = None
model_leres = None
model_uniformer = None
model_pidinet = None
model_color = None
model_lineart = None
model_lineart_coarse = None
model_lineart_anime = None
model_manga_line = None
model_zoe_depth = None
model_oneformer_coco = None
model_oneformer_ade20k = None
model_shuffle = None
model_anime_face_segment = None
model_te_hed = None


def hed(img, res=512, **kwargs):
    return _run_padded("model_hed", "annotator.hed", "apply_hed", img, res)


def hed_safe(img, res=512, **kwargs):
    return _run_padded("model_hed", "annotator.hed", "apply_hed", img, res, call_kwargs={"is_safe": True})


def unload_hed():
    _unload_slot("model_hed", "annotator.hed", "unload_hed_model")


def scribble_hed(img, res=512, **kwargs):
    result, _ = hed(img, res)
    return _scribble_post(result)


def mediapipe_face(img, res=512, thr_a: int = 10, thr_b: float = 0.5, **kwargs):
    return _run_padded("model_mediapipe_face", "annotator.mediapipe_face", "apply_mediapipe_face", img, res, call_kwargs={"max_faces": int(thr_a), "min_confidence": thr_b})


def mlsd(img, res=512, thr_a=0.1, thr_b=0.1, **kwargs):
    return _run_padded("model_mlsd", "annotator.mlsd", "apply_mlsd", img, res, call_args=(thr_a, thr_b))


def unload_mlsd():
    _unload_slot("model_mlsd", "annotator.mlsd", "unload_mlsd_model")


def depth_anything(img, res: int = 512, colored: bool = True, **kwargs):
    return _run_padded("model_depth_anything", "annotator.depth_anything", "DepthAnythingDetector", img, res, factory=lambda cls: cls(devices.get_device_for("controlnet")), call_kwargs={"colored": colored})


def unload_depth_anything():
    _unload_slot("model_depth_anything")


def depth_anything_v2(img, res: int = 512, colored: bool = True, **kwargs):
    return _run_padded("model_depth_anything_v2", "annotator.depth_anything_v2", "DepthAnythingV2Detector", img, res, factory=lambda cls: cls(devices.get_device_for("controlnet")), call_kwargs={"colored": colored})


def unload_depth_anything_v2():
    _unload_slot("model_depth_anything_v2")


def midas(img, res=512, a=np.pi * 2.0, **kwargs):
    img, remove_pad = resize_image_with_pad(img, res)
    result, _ = _load_slot("model_midas", "annotator.midas", "apply_midas")(img, a)
    return remove_pad(result), True


def midas_normal(img, res=512, a=np.pi * 2.0, thr_a=0.4, **kwargs):
    img, remove_pad = resize_image_with_pad(img, res)
    _, result = _load_slot("model_midas", "annotator.midas", "apply_midas")(img, a, thr_a)
    return remove_pad(result), True


def unload_midas():
    _unload_slot("model_midas", "annotator.midas", "unload_midas_model")


def leres(img, res=512, a=np.pi * 2.0, thr_a=0, thr_b=0, boost=False, **kwargs):
    return _run_padded("model_leres", "annotator.leres", "apply_leres", img, res, call_args=(thr_a, thr_b), call_kwargs={"boost": boost})


def unload_leres():
    _unload_slot("model_leres", "annotator.leres", "unload_leres_model")


class OpenposeModel:
    def __init__(self) -> None:
        self.model_openpose = None

    def run_model(self, img: np.ndarray, include_body: bool, include_hand: bool, include_face: bool, use_dw_pose: bool = False, use_animal_pose: bool = False, json_pose_callback: Callable[[str], None] = None, res: int = 512, **kwargs) -> Tuple[np.ndarray, bool]:
        if json_pose_callback is None:
            json_pose_callback = lambda x: None
        img, remove_pad = resize_image_with_pad(img, res)
        if self.model_openpose is None:
            from annotator.openpose import OpenposeDetector

            self.model_openpose = OpenposeDetector()
        return remove_pad(self.model_openpose(img, include_body=include_body, include_hand=include_hand, include_face=include_face, use_dw_pose=use_dw_pose, use_animal_pose=use_animal_pose, json_pose_callback=json_pose_callback)), True

    def unload(self):
        if self.model_openpose is not None:
            self.model_openpose.unload_model()


g_openpose_model = OpenposeModel()


def uniformer(img, res=512, **kwargs):
    return _run_padded("model_uniformer", "annotator.uniformer", "apply_uniformer", img, res)


def unload_uniformer():
    _unload_slot("model_uniformer", "annotator.uniformer", "unload_uniformer_model")


def pidinet(img, res=512, **kwargs):
    return _run_padded("model_pidinet", "annotator.pidinet", "apply_pidinet", img, res)


def pidinet_ts(img, res=512, **kwargs):
    return _run_padded("model_pidinet", "annotator.pidinet", "apply_pidinet", img, res, call_kwargs={"apply_fliter": True})


def pidinet_safe(img, res=512, **kwargs):
    return _run_padded("model_pidinet", "annotator.pidinet", "apply_pidinet", img, res, call_kwargs={"is_safe": True})


def scribble_pidinet(img, res=512, **kwargs):
    result, _ = pidinet(img, res)
    return _scribble_post(result)


def unload_pidinet():
    _unload_slot("model_pidinet", "annotator.pidinet", "unload_pid_model")


def color(img, res=512, **kwargs):
    img = HWC3(img)
    return _load_slot("model_color", "annotator.color", "apply_color")(img, res=res), True


def lineart(img, res=512, **kwargs):
    return _run_padded("model_lineart", "annotator.lineart", "LineartDetector", img, res, factory=lambda cls: cls(cls.model_default), invert_out=True)


def unload_lineart():
    _unload_slot("model_lineart")


def lineart_coarse(img, res=512, **kwargs):
    return _run_padded("model_lineart_coarse", "annotator.lineart", "LineartDetector", img, res, factory=lambda cls: cls(cls.model_coarse), invert_out=True)


def unload_lineart_coarse():
    _unload_slot("model_lineart_coarse")


def lineart_anime(img, res=512, **kwargs):
    return _run_padded("model_lineart_anime", "annotator.lineart_anime", "LineartAnimeDetector", img, res, factory=lambda cls: cls(), invert_out=True)


def unload_lineart_anime():
    _unload_slot("model_lineart_anime")


def lineart_anime_denoise(img, res=512, **kwargs):
    return _run_padded("model_manga_line", "annotator.manga_line", "MangaLineExtration", img, res, factory=lambda cls: cls())


def unload_lineart_anime_denoise():
    _unload_slot("model_manga_line")


def zoe_depth(img, res=512, **kwargs):
    return _run_padded("model_zoe_depth", "annotator.zoe", "ZoeDetector", img, res, factory=lambda cls: cls())


def unload_zoe_depth():
    _unload_slot("model_zoe_depth")


def oneformer_coco(img, res=512, **kwargs):
    return _run_padded("model_oneformer_coco", "annotator.oneformer", "OneformerDetector", img, res, factory=lambda cls: cls(cls.configs["coco"]))


def unload_oneformer_coco():
    _unload_slot("model_oneformer_coco")


def oneformer_ade20k(img, res=512, **kwargs):
    return _run_padded("model_oneformer_ade20k", "annotator.oneformer", "OneformerDetector", img, res, factory=lambda cls: cls(cls.configs["ade20k"]))


def unload_oneformer_ade20k():
    _unload_slot("model_oneformer_ade20k")


def shuffle(img, res=512, **kwargs):
    img, remove_pad = resize_image_with_pad(img, res)
    img = remove_pad(img)
    return _load_slot("model_shuffle", "annotator.shuffle", "ContentShuffleDetector", factory=lambda cls: cls())(img), True


def anime_face_segment(img, res=512, **kwargs):
    return _run_padded("model_anime_face_segment", "annotator.anime_face_segment", "AnimeFaceSegment", img, res, factory=lambda cls: cls())


def unload_anime_face_segment():
    _unload_slot("model_anime_face_segment")


def densepose(img, res=512, cmap="viridis", **kwargs):
    img, remove_pad = resize_image_with_pad(img, res)
    from annotator.densepose import apply_densepose

    return remove_pad(apply_densepose(img, cmap=cmap)), True


def unload_densepose():
    from annotator.densepose import unload_model

    unload_model()


def te_hed(img, res=512, thr_a=2, **kwargs):
    return _run_padded("model_te_hed", "annotator.teed", "TEEDDector", img, res, factory=lambda cls: cls(), call_kwargs={"safe_steps": int(thr_a)})


def unload_te_hed():
    _unload_slot("model_te_hed")


class InsightFaceModel:
    def __init__(self, face_analysis_model_name: str = "buffalo_l"):
        self.model = None
        self.face_analysis_model_name = face_analysis_model_name
        self.antelopev2_installed = False

    def install_antelopev2(self):
        """insightface's github release on antelopev2 model is down. Downloading
        from huggingface mirror."""
        from modules.modelloader import load_file_from_url
        from modules_forge.shared import models_path

        model_root = os.path.join(models_path, "insightface", "models", "antelopev2")
        os.makedirs(model_root, exist_ok=True)
        for local_file, url in (
            ("1k3d68.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/1k3d68.onnx"),
            ("2d106det.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/2d106det.onnx"),
            ("genderage.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/genderage.onnx"),
            ("glintr100.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/glintr100.onnx"),
            ("scrfd_10g_bnkps.onnx", "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/scrfd_10g_bnkps.onnx"),
        ):
            local_path = os.path.join(model_root, local_file)
            if not os.path.exists(local_path):
                load_file_from_url(url, model_dir=model_root)
        self.antelopev2_installed = True

    def load_model(self):
        if self.model is None:
            from insightface.app import FaceAnalysis

            from modules_forge.shared import models_path

            self.model = FaceAnalysis(
                name=self.face_analysis_model_name,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                root=os.path.join(models_path, "insightface"),
            )
            self.model.prepare(ctx_id=0, det_size=(640, 640))

    def run_model_instant_id(self, img: np.ndarray, res: int = 512, return_keypoints: bool = False, **kwargs) -> Tuple[Union[np.ndarray, torch.Tensor], bool]:
        def draw_kps(img: np.ndarray, kps, color_list=[(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]):
            stickwidth = 4
            limbSeq = np.array([[0, 2], [1, 2], [3, 2], [4, 2]])
            kps = np.array(kps)

            h, w, _ = img.shape
            out_img = np.zeros([h, w, 3])

            for i in range(len(limbSeq)):
                index = limbSeq[i]
                color = color_list[index[0]]

                x = kps[index][:, 0]
                y = kps[index][:, 1]
                length = ((x[0] - x[1]) ** 2 + (y[0] - y[1]) ** 2) ** 0.5
                angle = math.degrees(math.atan2(y[0] - y[1], x[0] - x[1]))
                polygon = cv2.ellipse2Poly((int(np.mean(x)), int(np.mean(y))), (int(length / 2), stickwidth), int(angle), 0, 360, 1)
                out_img = cv2.fillConvexPoly(out_img.copy(), polygon, color)
            out_img = (out_img * 0.6).astype(np.uint8)

            for idx_kp, kp in enumerate(kps):
                color = color_list[idx_kp]
                x, y = kp
                out_img = cv2.circle(out_img.copy(), (int(x), int(y)), 10, color, -1)

            return out_img.astype(np.uint8)

        if not self.antelopev2_installed:
            self.install_antelopev2()
        self.load_model()

        img, remove_pad = resize_image_with_pad(img, res)
        face_info = self.model.get(img)
        if not face_info:
            raise Exception("Insightface: No face found in image.")
        if len(face_info) > 1:
            print("Insightface: More than one face is detected in the image. Only the biggest one will be used.")
        face_info = sorted(face_info, key=lambda x: (x["bbox"][2] - x["bbox"][0]) * x["bbox"][3] - x["bbox"][1])[-1]
        if return_keypoints:
            return remove_pad(draw_kps(img, face_info["kps"])), True
        return torch.from_numpy(face_info["embedding"]), False


g_insight_face_instant_id_model = InsightFaceModel(face_analysis_model_name="antelopev2")
