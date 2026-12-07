import functools

from legacy_preprocessors import preprocessor as p


def _s(label, mn, mx, val, step=None):
    d = {"label": label, "minimum": mn, "maximum": mx, "value": val}
    if step is not None:
        d["step"] = step
    return d


_RES = _s("Resolution", 64, 2048, 512)
_LERES = (_s("Remove Near %", 0, 100, 0, 0.1), _s("Remove Background %", 0, 100, 0, 0.1))
_POSE_UNLOAD = p.g_openpose_model.unload


def _pose(body, hand, face, **extra):
    return functools.partial(p.g_openpose_model.run_model, include_body=body, include_hand=hand, include_face=face, **extra)


def _entry(label, fn, *, unload=None, model=None, res=False, s1=None, s2=None, s3=None, priority=0, tags=(), **extra):
    return {
        "label": label,
        "call_function": fn,
        "unload_function": unload,
        "managed_model": model,
        "model_free": False,
        "no_control_mode": False,
        "resolution": dict(_RES) if res else None,
        "slider_1": dict(s1) if s1 is not None else None,
        "slider_2": dict(s2) if s2 is not None else None,
        "slider_3": dict(s3) if s3 is not None else None,
        "priority": priority,
        "tags": list(tags),
        **extra,
    }


_RAW = (
    ("invert (from white bg & black line)", p.invert, dict(priority=20, tags=("Canny", "Lineart", "Scribble", "Sketch", "MLSD"))),
    ("animal_openpose", _pose(True, False, False, use_animal_pose=True), dict(unload=_POSE_UNLOAD, model="g_openpose_model", res=True, tags=("OpenPose",))),
    ("blur_gaussian", p.blur_gaussian, dict(res=True, s1=_s("Sigma", 0.01, 64.0, 9.0), tags=("Tile", "Blur"))),
    ("densepose (pruple bg & purple torso)", functools.partial(p.densepose, cmap="viridis"), dict(unload=p.unload_densepose, model="unknown", res=True, tags=("OpenPose",))),
    ("densepose_parula (black bg & blue torso)", functools.partial(p.densepose, cmap="parula"), dict(unload=p.unload_densepose, model="unknown", res=True, tags=("OpenPose",))),
    ("depth_anything", functools.partial(p.depth_anything, colored=False), dict(unload=p.unload_depth_anything, model="model_depth_anything", tags=("Depth",))),
    ("depth_anything_v2", functools.partial(p.depth_anything_v2, colored=False), dict(unload=p.unload_depth_anything_v2, model="model_depth_anything_v2", tags=("Depth",))),
    ("depth_leres", functools.partial(p.leres, boost=False), dict(unload=p.unload_leres, model="model_leres", res=True, s1=_LERES[0], s2=_LERES[1], tags=("Depth",))),
    ("depth_leres++", functools.partial(p.leres, boost=True), dict(model="model_leres", res=True, s1=_LERES[0], s2=_LERES[1], tags=("Depth",))),
    ("depth_midas", p.midas, dict(unload=p.unload_midas, model="model_midas", res=True, priority=100, tags=("Depth",))),
    ("depth_zoe", p.zoe_depth, dict(unload=p.unload_zoe_depth, model="model_zoe_depth", tags=("Depth",))),
    ("dw_openpose_full", _pose(True, True, True, use_dw_pose=True), dict(unload=_POSE_UNLOAD, model="g_openpose_model", res=True, tags=("OpenPose",))),
    ("instant_id_face_keypoints", functools.partial(p.g_insight_face_instant_id_model.run_model_instant_id, return_keypoints=True), dict(model="unknown", tags=("Instant-ID",))),
    ("lineart_anime", p.lineart_anime, dict(unload=p.unload_lineart_anime, model="model_lineart_anime", tags=("Lineart",))),
    ("lineart_anime_denoise", p.lineart_anime_denoise, dict(unload=p.unload_lineart_anime_denoise, model="model_manga_line", tags=("Lineart",))),
    ("lineart_coarse", p.lineart_coarse, dict(unload=p.unload_lineart_coarse, model="model_lineart_coarse", tags=("Lineart",))),
    ("lineart_realistic", p.lineart, dict(unload=p.unload_lineart, model="model_lineart", tags=("Lineart",))),
    ("lineart_standard (from white bg & black line)", p.lineart_standard, dict(priority=100, tags=("Lineart",))),
    ("mediapipe_face", p.mediapipe_face, dict(model="model_mediapipe_face", res=True, s1=_s("Max Faces", 1, 10, 1, 1), s2=_s("Min Face Confidence", 0.01, 1.0, 0.5, 0.01))),
    ("mlsd", p.mlsd, dict(unload=p.unload_mlsd, model="model_mlsd", res=True, s1=_s("MLSD Value Threshold", 0.01, 2.0, 0.1, 0.01), s2=_s("MLSD Distance Threshold", 0.01, 20.0, 0.1, 0.01), priority=100, tags=("MLSD",), use_soft_projection_in_hr_fix=True)),
    ("normal_midas", p.midas_normal, dict(unload=p.unload_midas, model="model_midas", res=True, s1=_s("Normal Background Threshold", 0.0, 1.0, 0.4, 0.01), tags=("NormalMap",))),
    ("openpose", _pose(True, False, False), dict(unload=_POSE_UNLOAD, model="g_openpose_model", res=True, tags=("OpenPose",))),
    ("openpose_face", _pose(True, False, True), dict(unload=_POSE_UNLOAD, model="g_openpose_model", tags=("OpenPose",))),
    ("openpose_faceonly", _pose(False, False, True), dict(model="g_openpose_model", tags=("OpenPose",))),
    ("openpose_full", _pose(True, True, True), dict(unload=_POSE_UNLOAD, model="g_openpose_model", res=True, priority=100, tags=("OpenPose",))),
    ("openpose_hand", _pose(True, True, False), dict(unload=_POSE_UNLOAD, model="g_openpose_model", tags=("OpenPose",))),
    ("scribble_hed", p.scribble_hed, dict(model="model_hed", res=True, tags=("Scribble", "Sketch"))),
    ("scribble_pidinet", p.scribble_pidinet, dict(model="model_pidinet", priority=100, tags=("Scribble", "Sketch"))),
    ("scribble_xdog", p.scribble_xdog, dict(res=True, s1=_s("XDoG Threshold", 1, 64, 32), tags=("Scribble", "Sketch"))),
    ("seg_anime_face", p.anime_face_segment, dict(unload=p.unload_anime_face_segment, model="model_anime_face_segment", res=True, tags=("Segmentation",))),
    ("seg_ofade20k", p.oneformer_ade20k, dict(unload=p.unload_oneformer_ade20k, model="model_oneformer_ade20k", priority=100, tags=("Segmentation",))),
    ("seg_ofcoco", p.oneformer_coco, dict(unload=p.unload_oneformer_coco, model="model_oneformer_coco", tags=("Segmentation",))),
    ("seg_ufade20k", p.uniformer, dict(unload=p.unload_uniformer, model="model_uniformer", res=True, tags=("Segmentation",))),
    ("shuffle", p.shuffle, dict(priority=100, tags=("Shuffle",))),
    ("softedge_hed", p.hed, dict(unload=p.unload_hed, model="model_hed", res=True, tags=("SoftEdge",))),
    ("softedge_hedsafe", p.hed_safe, dict(model="model_hed", res=True, tags=("SoftEdge",))),
    ("softedge_pidinet", p.pidinet, dict(unload=p.unload_pidinet, model="model_pidinet", priority=100, tags=("SoftEdge",))),
    ("softedge_pidisafe", p.pidinet_safe, dict(model="model_pidinet", tags=("SoftEdge",))),
    ("softedge_teed", p.te_hed, dict(unload=p.unload_te_hed, model="model_te_hed", res=True, s1=_s("Safe Steps", 0, 10, 2, 1), tags=("SoftEdge",))),
    ("t2ia_color_grid", p.color, dict(res=True, tags=("T2I-Adapter",))),
    ("t2ia_sketch_pidi", p.pidinet_ts, dict(model="model_pidinet", tags=("T2I-Adapter",))),
    ("threshold", p.threshold, dict(res=True, s1=_s("Binarization Threshold", 0, 255, 127))),
)

legacy_preprocessors = {name: _entry(name, fn, **opts) for name, fn, opts in _RAW}
