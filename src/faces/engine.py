"""Face engine: find faces in a picture and turn each face into 512 numbers (ArcFace).

Only this file imports insightface, so changing the model later = change only this file.

Models (both = SCRFD-10G to find faces + ArcFace for the 512 numbers):
    antelopev2   ArcFace R100  more accurate, a bit slower -> best for clear CCTV (default)
    buffalo_l    ArcFace R50   fast, good
Vectors of the two models can NOT be compared: the db keeps the model name on every
vector (see db.py). Switching model = start a new db (--reset) or people get stored again.

License: insightface pretrained models are for NON-COMMERCIAL research only.
"""

import logging
import shutil
from dataclasses import dataclass

import numpy as np

from src.paths import ROOT

log = logging.getLogger(__name__)

MODEL_DIR = ROOT / "models" / "insightface"  # model downloads here the first time
MODELS = ("buffalo_l", "antelopev2")


def fix_nested_model_folder(name: str) -> None:
    """antelopev2's zip unpacks as models/antelopev2/antelopev2/*.onnx, but insightface
    looks in models/antelopev2/*.onnx. Move the files up one folder (once)."""
    top = MODEL_DIR / "models" / name
    inner = top / name
    if inner.is_dir() and not list(top.glob("*.onnx")) and list(inner.glob("*.onnx")):
        for f in inner.iterdir():
            shutil.move(str(f), str(top / f.name))
        inner.rmdir()
        log.info("moved %s model files from %s up to %s", name, inner, top)


def pick_device() -> tuple[list[str], int]:
    """GPU if onnxruntime-gpu + CUDA work, else CPU. Returns (providers, ctx_id)."""
    try:
        import torch  # noqa: F401  loads the CUDA / cuDNN files onnxruntime needs (Windows)
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        if "CUDAExecutionProvider" in ort.get_available_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], 0  # 0 = first GPU
    except Exception:
        pass
    return ["CPUExecutionProvider"], -1  # -1 = CPU


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    score: float  # how sure the detector is that this is a face (0..1)
    embedding: np.ndarray | None  # 512 numbers from ArcFace, length 1. None = not run yet
    kps: np.ndarray | None = None  # 5 points (x, y): left eye, right eye, nose, mouth L, mouth R
    emb_norm: float = 0.0  # length of the raw 512 numbers: higher = ArcFace more sure (~15..30)

    @property
    def size(self) -> int:
        """Smaller side of the box in pixels (tiny faces recognise badly)."""
        x1, y1, x2, y2 = self.box
        return min(x2 - x1, y2 - y1)


class FaceEngine:
    def __init__(self, min_score: float = 0.6, det_size: tuple[int, int] = (640, 640),
                 min_face_px: int = 20, model: str = "antelopev2"):
        if model not in MODELS:
            raise ValueError(f"unknown face model {model!r}, use one of {MODELS}")
        providers, ctx_id = pick_device()
        from insightface.app import FaceAnalysis  # heavy import, only when used

        self.model = model

        def load():  # SCRFD (find faces) + ArcFace (512 numbers per face)
            return FaceAnalysis(name=model, root=str(MODEL_DIR),
                                allowed_modules=["detection", "recognition"],  # no age/gender
                                providers=providers)

        fix_nested_model_folder(model)
        try:
            self.app = load()  # downloads the model the first time
        except Exception:
            # first download of antelopev2 often unpacks one folder too deep: fix + retry once
            fix_nested_model_folder(model)
            self.app = load()
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
        self.device = "GPU" if ctx_id >= 0 else "CPU"
        self.min_score = min_score
        self.min_face_px = min_face_px  # smaller faces: dropped (too small to recognise)
        self.skipped = 0  # tiny faces dropped (for the summary)
        self.embedded = 0  # ArcFace runs (for the summary)

    def detect(self, image: np.ndarray) -> list[Face]:
        """Step 1 (cheap, once per frame): where are the faces? No 512 numbers yet
        (embedding is None). Unsure and tiny faces are dropped here."""
        bboxes, kpss = self.app.det_model.detect(image, max_num=0, metric="default")
        faces = []
        for i in range(bboxes.shape[0]):
            x1, y1, x2, y2, score = (float(v) for v in bboxes[i, :5])
            if score < self.min_score:  # too unsure: skip
                continue
            if min(x2 - x1, y2 - y1) < self.min_face_px:  # too small: skip
                self.skipped += 1
                continue
            kps = np.asarray(kpss[i], dtype=np.float32) if kpss is not None else None
            faces.append(Face((int(x1), int(y1), int(x2), int(y2)), score, None, kps))
        return faces

    def embed(self, image: np.ndarray, face: Face) -> Face:
        """Step 2 (the slow part, once per face): ArcFace 512 numbers. Fills face.embedding."""
        from insightface.app.common import Face as InsightFace

        f = InsightFace(bbox=np.array(face.box, dtype=np.float32), kps=face.kps,
                        det_score=face.score)
        self.app.models["recognition"].get(image, f)  # fills f.embedding (raw 512 numbers)
        raw = np.asarray(f.embedding, dtype=np.float32)
        face.emb_norm = float(np.linalg.norm(raw))
        face.embedding = raw / max(face.emb_norm, 1e-9)  # length 1
        self.embedded += 1
        return face

    def find(self, image: np.ndarray) -> list[Face]:
        """detect + embed every face (simple use, e.g. one photo)."""
        return [self.embed(image, f) for f in self.detect(image)]