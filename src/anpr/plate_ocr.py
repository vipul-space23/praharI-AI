"""Read the text on a plate photo with PaddleOCR (CPU).

Example:
    ocr = PlateOCR()
    ocr.read(plate_crop)   ->  ("KA 02 MM 9091", 0.97)      or ("", 0.0) if nothing read

Two-line plates (bikes, trucks): PaddleOCR returns 2 lines -> joined top line first.
"""

import os

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")  # skip slow internet check

import torch  # noqa: F401,E402  — MUST load before paddle on Windows, or torch DLLs fail
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from paddleocr import PaddleOCR  # noqa: E402

MIN_HEIGHT = 48  # small plates are made bigger first, OCR reads them better


class PlateOCR:
    def __init__(self):
        # enable_mkldnn=False: paddle 3.3 CPU speed-up has a bug on Windows ("ConvertPirAttribute...").
        self.ocr = PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
        )

    def read(self, plate_crop: np.ndarray) -> tuple[str, float]:
        if plate_crop.size == 0:
            return "", 0.0
        h = plate_crop.shape[0]
        if h < MIN_HEIGHT:
            scale = MIN_HEIGHT / h
            plate_crop = cv2.resize(plate_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        r = self.ocr.predict(plate_crop)[0]
        texts, scores, polys = r["rec_texts"], r["rec_scores"], r["rec_polys"]
        if not texts:
            return "", 0.0
        # Sort lines top to bottom (by the middle y of each text box).
        order = sorted(range(len(texts)), key=lambda i: float(np.mean(np.asarray(polys[i])[:, 1])))
        text = " ".join(texts[i] for i in order)
        conf = float(np.mean([scores[i] for i in order]))
        return text, conf
