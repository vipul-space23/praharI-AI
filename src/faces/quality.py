"""How good is one face photo? A score 0..1 from simple checks (no extra model).

    quality = size x sharpness x front-facing x detector-sure x brightness x ArcFace-sure

Each check is 0..1 (1 = perfect). Multiplying means ONE bad thing (blurry, or side face,
or too dark) pulls the whole score down.
Example: big sharp front face ~0.6-0.9, small blurry side face ~0.01-0.05.
"""

import cv2
import numpy as np

from src.faces.engine import Face

GOOD_SIZE_PX = 80  # faces this big (or bigger) get full marks for size
SHARP_HALF = 100.0  # edge sharpness that gives 0.5 marks (more = sharper)
GOOD_NORM = 25.0  # ArcFace raw length that gives full marks


def size_score(face: Face) -> float:
    return min(face.size / GOOD_SIZE_PX, 1.0)


def sharp_score(sharp: float) -> float:
    return sharp / (sharp + SHARP_HALF)  # 0 -> 0, 100 -> 0.5, 300 -> 0.75 (never quite 1)


def frontal_score(kps: np.ndarray | None) -> float:
    """1 = looking straight at the camera, 0 = side view.
    Facing the camera, the nose is halfway between the eyes. Turned away, it moves to one side."""
    if kps is None or len(kps) < 3:
        return 0.5  # unknown: middle mark
    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    eye_dist = float(np.linalg.norm(right_eye - left_eye))
    if eye_dist < 1:
        return 0.0
    mid_x = (left_eye[0] + right_eye[0]) / 2
    off = abs(float(nose[0] - mid_x)) / eye_dist  # 0 = centred, 0.5 = nose at an eye
    return max(0.0, 1.0 - 2.0 * off)


def brightness_score(pic: np.ndarray) -> float:
    """1 when the face is neither too dark nor too bright."""
    if pic.size == 0:
        return 0.0
    mean = float(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).mean())  # 0 black .. 255 white
    if 60 <= mean <= 200:
        return 1.0
    return max(0.0, mean / 60) if mean < 60 else max(0.0, (255 - mean) / 55)


def norm_score(face: Face) -> float:
    return min(face.emb_norm / GOOD_NORM, 1.0) if face.emb_norm else 0.5


def pre_quality(face: Face, pic: np.ndarray, sharp: float) -> float:
    """Quality WITHOUT the ArcFace part: known before running ArcFace (cheap).
    Used to decide if running ArcFace on this face is worth it."""
    return (size_score(face) * sharp_score(sharp) * frontal_score(face.kps)
            * face.score * brightness_score(pic))


def quality(face: Face, pic: np.ndarray, sharp: float) -> float:
    """Full quality (after ArcFace ran on this face)."""
    return pre_quality(face, pic, sharp) * norm_score(face)
