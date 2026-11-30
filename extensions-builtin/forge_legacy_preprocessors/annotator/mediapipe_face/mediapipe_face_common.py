"""MediaPipe face mesh annotator.

MediaPipe 0.10.30 and later (the only builds for Python 3.13) dropped the
legacy ``solutions`` API, so the face mesh comes from the Tasks API
``FaceLandmarker`` with its published ``face_landmarker.task`` model. The
drawing reproduces the old ControlNet face annotation: coloured contours for
the face oval, eyes, eyebrows and lips, plus a small square on each pupil.
"""

import os

import cv2
import numpy

min_face_size_pixels: int = 64
f_thick = 2
f_rad = 1

# Colours are listed in BGR order (as the old drawing was) and flipped to RGB
# at the end.
right_iris_color = (10, 200, 250)
right_eye_color = (10, 200, 180)
right_eyebrow_color = (10, 220, 180)
left_iris_color = (250, 200, 10)
left_eye_color = (180, 200, 10)
left_eyebrow_color = (180, 220, 10)
mouth_color = (10, 180, 10)
head_color = (10, 200, 10)

iris_landmark_colors = {468: right_iris_color, 473: left_iris_color}

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
FACE_LANDMARKER_FILE = "face_landmarker.task"


def _connection_pairs(connections):
    pairs = []
    for c in connections:
        if hasattr(c, "start"):
            pairs.append((int(c.start), int(c.end)))
        else:
            pairs.append((int(c[0]), int(c[1])))
    return pairs


def face_connection_colors(connections_namespace) -> dict:
    """Map each (start, end) landmark pair to its colour.

    ``connections_namespace`` is the Tasks API ``FaceLandmarksConnections``.
    """
    spec = {}
    groups = (
        ("FACE_LANDMARKS_FACE_OVAL", head_color),
        ("FACE_LANDMARKS_LEFT_EYE", left_eye_color),
        ("FACE_LANDMARKS_LEFT_EYEBROW", left_eyebrow_color),
        ("FACE_LANDMARKS_RIGHT_EYE", right_eye_color),
        ("FACE_LANDMARKS_RIGHT_EYEBROW", right_eyebrow_color),
        ("FACE_LANDMARKS_LIPS", mouth_color),
    )
    for name, color in groups:
        for pair in _connection_pairs(getattr(connections_namespace, name)):
            spec[pair] = color
    return spec


def _in_frame(landmark) -> bool:
    return 0.0 <= landmark.x < 1.0 and 0.0 <= landmark.y < 1.0


def _pixel(landmark, width: int, height: int):
    return (
        min(int(landmark.x * width), width - 1),
        min(int(landmark.y * height), height - 1),
    )


def draw_face(image, landmarks, connection_colors: dict, halfwidth: int = 2):
    """Draw one face's contours and pupils on a BGR ``image`` in place."""
    height, width = image.shape[:2]
    for (start, end), color in connection_colors.items():
        if start >= len(landmarks) or end >= len(landmarks):
            continue
        a, b = landmarks[start], landmarks[end]
        if not (_in_frame(a) and _in_frame(b)):
            continue
        cv2.line(image, _pixel(a, width, height), _pixel(b, width, height), color, f_thick)
    for idx, color in iris_landmark_colors.items():
        if idx >= len(landmarks) or not _in_frame(landmarks[idx]):
            continue
        x, y = int(width * landmarks[idx].x), int(height * landmarks[idx].y)
        image[y - halfwidth:y + halfwidth, x - halfwidth:x + halfwidth, :] = color


def face_is_large_enough(landmarks, width: int, height: int) -> bool:
    if min_face_size_pixels <= 0:
        return True
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    face_width = (max(xs) - min(xs)) * width
    face_height = (max(ys) - min(ys)) * height
    return min(face_width, face_height) >= min_face_size_pixels


def reverse_channels(image):
    """Given a numpy array in RGB form, convert to BGR.  Will also convert from BGR to RGB."""
    return image[:, :, ::-1]


def _model_path() -> str:
    from annotator.annotator_path import models_path
    from annotator.util import load_model

    model_dir = os.path.join(models_path, "mediapipe")
    return load_model(FACE_LANDMARKER_FILE, FACE_LANDMARKER_URL, model_dir)


def detect_faces(img_rgb, max_faces: int, min_confidence: float):
    """Return a list of faces, each a list of normalised landmarks."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_model_path()),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=max(1, int(max_faces)),
        min_face_detection_confidence=float(min_confidence),
        min_face_presence_confidence=float(min_confidence),
    )
    try:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=numpy.ascontiguousarray(img_rgb))
    except OSError as e:
        # The Tasks runtime links against EGL/GLES even on CPU; headless Linux
        # images often lack them.
        raise RuntimeError(f"MediaPipe could not load its runtime ({e}). On Linux install libegl1 and libgles2.") from e
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(image)
    return list(result.face_landmarks or [])


def generate_annotation(
        img_rgb,
        max_faces: int,
        min_confidence: float
):
    """
    Find up to 'max_faces' inside the provided input image.
    If min_face_size_pixels is provided and nonzero it will be used to filter faces that occupy less than this many
    pixels in the image.
    """
    img_height, img_width, img_channels = img_rgb.shape
    assert img_channels == 3

    faces = detect_faces(img_rgb, max_faces, min_confidence)
    if not faces:
        print("No faces detected in controlnet image for Mediapipe face annotator.")
        return numpy.zeros_like(img_rgb)

    from mediapipe.tasks.python.vision import FaceLandmarksConnections

    colors = face_connection_colors(FaceLandmarksConnections)
    empty = numpy.zeros_like(img_rgb)
    for landmarks in faces:
        if face_is_large_enough(landmarks, img_width, img_height):
            draw_face(empty, landmarks, colors, 2)

    # Flip BGR back to RGB.
    return reverse_channels(empty).copy()
