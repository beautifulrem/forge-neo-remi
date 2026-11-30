"""The mediapipe_face annotator draws with the Tasks API (mediapipe >= 0.10.30 has no mp.solutions)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

MODULE = Path(__file__).resolve().parents[1] / "extensions-builtin" / "forge_legacy_preprocessors" / "annotator" / "mediapipe_face" / "mediapipe_face_common.py"


def _load():
    spec = importlib.util.spec_from_file_location("remi_mediapipe_face_common", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lm(x, y):
    return SimpleNamespace(x=x, y=y, z=0.0, visibility=None, presence=None)


def test_module_imports_without_the_removed_solutions_api():
    source = MODULE.read_text()
    assert "mp.solutions" not in source
    _load()  # no mediapipe import at module level


def test_draw_face_draws_coloured_contours_and_pupils():
    mod = _load()
    groups = {name: [] for name in (
        "FACE_LANDMARKS_FACE_OVAL", "FACE_LANDMARKS_LEFT_EYE", "FACE_LANDMARKS_LEFT_EYEBROW",
        "FACE_LANDMARKS_RIGHT_EYE", "FACE_LANDMARKS_RIGHT_EYEBROW", "FACE_LANDMARKS_LIPS")}
    groups["FACE_LANDMARKS_FACE_OVAL"] = [SimpleNamespace(start=0, end=1)]
    groups["FACE_LANDMARKS_LIPS"] = [(2, 3)]
    colors = mod.face_connection_colors(SimpleNamespace(**groups))
    assert colors == {(0, 1): mod.head_color, (2, 3): mod.mouth_color}

    landmarks = [_lm(0.1, 0.1), _lm(0.9, 0.1), _lm(0.3, 0.8), _lm(0.7, 0.8)] + [_lm(0.5, 0.5)] * 470
    landmarks[468] = _lm(0.25, 0.4)
    landmarks[473] = _lm(0.75, 0.4)
    image = np.zeros((100, 100, 3), np.uint8)
    mod.draw_face(image, landmarks, colors)
    assert tuple(image[10, 50]) == mod.head_color
    assert tuple(image[80, 50]) == mod.mouth_color
    assert tuple(image[40, 25]) == mod.right_iris_color
    assert tuple(image[40, 75]) == mod.left_iris_color
    assert tuple(image[95, 5]) == (0, 0, 0)


def test_small_faces_are_filtered():
    mod = _load()
    small = [_lm(0.40, 0.40), _lm(0.45, 0.45)]
    large = [_lm(0.1, 0.1), _lm(0.9, 0.9)]
    assert not mod.face_is_large_enough(small, 512, 512)
    assert mod.face_is_large_enough(large, 512, 512)
