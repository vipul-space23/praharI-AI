"""Write down one person (one finished track): photo + SQLite sighting row + one JSON line.

ONE photo per person, saved ONCE: the first time they are seen (best face of that first
visit). Never replaced, no photo per visit. All in one folder, name starts with the id:
    <dir>/persons/person_0001_cam1_2026-11-28_10-15-32.jpg
                  person id   camera  local time first seen
    <dir>/faces.db      faces.image = that path; sightings.image = the same path
    <dir>/faces.jsonl   one JSON object per line

    UNSURE visits (maybe a known person, not sure) are NOT a person photo: they go to
    their own folder so a human can check them:
    <dir>/crops/unsure/maybe_0003_sim0.38_2026-11-28_10-15-32_cam1_t9_q0.22.jpg  (most like 3)

    {"time": "...", "status": "not_found", "face_id": 1, "similarity": null,
     (status "detected" / "unsure"; unsure: face_id = who it might be)
     "video": "cam1", "seen_from": 2.0, "seen_to": 9.4, "video_time": 5.1,
     "image": "storage/faces/persons/person_0001_cam1_2026-11-28_10-15-32.jpg",
     "new_profile": true (= photo saved now, first time), "face_px": 51, ...}

Example: Ravi comes 100 times -> 1 photo (person_0003_...jpg), 100 sightings rows.
Find a person's photo: open storage/faces/persons/ and look for person_0003.
"""

import json
import logging
import re
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.faces.db import FaceDB, now, utc
from src.faces.matcher import Match
from src.faces.tracker import FaceTrack
from src.paths import ROOT

log = logging.getLogger(__name__)

MIN_PIC_PX = 240  # person photo: small faces are enlarged to this height (nicer to look at)
_jsonl_lock = threading.Lock()  # several camera threads append to the same faces.jsonl


def enlarge(pic: np.ndarray) -> np.ndarray:
    if 0 < pic.shape[0] < MIN_PIC_PX:
        scale = MIN_PIC_PX / pic.shape[0]
        pic = cv2.resize(pic, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return pic


def show_path(p: Path) -> str:
    """Path relative to the project root when possible (shorter, same on every PC)."""
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def save_pic(pic: np.ndarray, path: Path, big: bool = False) -> bool:
    """big=True: enlarge small faces (profile photo). False: original size (small file)."""
    if pic.size == 0:
        log.error("face: empty picture %s", path)
        return False
    if big:
        pic = enlarge(pic)
    if not cv2.imwrite(str(path), pic, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        log.error("face: cannot save picture %s", path)
        return False
    return True


class FaceLogger:
    def __init__(self, out_dir: Path, db: FaceDB):
        self.out_dir = Path(out_dir)
        self.db = db
        (self.out_dir / "crops").mkdir(parents=True, exist_ok=True)

    def update_profile(self, face_id: int, best, video: str = "",
                       start_ts: float | None = None) -> bool:
        """Save this person's ONE photo, only if they have none yet (first time seen).
        Never replaced later. ``best`` = a tracker Sample (best face of this visit).
        Name: persons/person_0001_cam1_2026-11-28_10-15-32.jpg (id, camera, local time).
        Returns True if saved now."""
        when = datetime.fromtimestamp(start_ts if start_ts is not None else time.time())
        cam = re.sub(r"[^\w-]", "_", Path(video).stem) or "cam"
        path = (self.out_dir / "persons"
                / f"person_{face_id:04d}_{cam}_{when:%Y-%m-%d_%H-%M-%S}.jpg")
        with self.db.lock:  # check + save as one step (2 cameras, same new person)
            if self.db.image_of(face_id):
                return False  # already has their photo: keep it
            path.parent.mkdir(parents=True, exist_ok=True)
            if save_pic(best.pic, path, big=True):
                self.db.set_image(face_id, show_path(path), best.quality)
                return True
        return False

    def log(self, match: Match, track: FaceTrack, video: str, early: Match | None = None,
            changed: bool = False) -> dict:
        best = track.best_photo()  # highest quality score of the whole visit
        start_ts = track.first_wall if track.first_wall is not None else time.time()
        end_ts = track.last_wall if track.last_wall is not None else start_ts
        new_profile = False

        if match.unsure:
            # NOT a person photo (may be someone else): crops/unsure/, to check by eye.
            # "maybe_0003" = most similar to person 3.
            # e.g. 2026-11-28_10-15-32_cam1_t3_q0.41.jpg (local time, camera, track, quality)
            visit_name = (f"{datetime.fromtimestamp(start_ts):%Y-%m-%d_%H-%M-%S}"
                          f"_{Path(video).stem}_t{track.track_id}_q{best.quality:.2f}.jpg")
            folder = self.out_dir / "crops" / "unsure"
            folder.mkdir(parents=True, exist_ok=True)
            visit_path = folder / f"maybe_{match.face_id:04d}_sim{match.similarity:.2f}_{visit_name}"
            image = show_path(visit_path) if save_pic(best.pic, visit_path) else ""
            profile = ""
        else:
            # one photo per person, saved the first time only; later visits point to it
            new_profile = self.update_profile(match.face_id, best, video, start_ts)
            profile = image = self.db.image_of(match.face_id)
            folder = self.out_dir / "persons"

        bbox = json.dumps(list(best.face.box))  # [x1, y1, x2, y2] of the best photo
        self.db.add_sighting(match.face_id, match.status, match.similarity, video,
                             round(best.video_time, 2), image,
                             start_time=utc(start_ts), end_time=utc(end_ts),
                             duration_sec=round(end_ts - start_ts, 1),
                             frames_seen=track.frames_seen or len(track.samples),
                             best_quality=round(best.quality, 3), bbox=bbox)
        rec = {
            "time": now(),  # UTC
            "status": match.status,
            "face_id": match.face_id,
            "similarity": None if match.similarity is None else round(match.similarity, 3),
            "camera": video,
            "start_time": utc(start_ts),
            "end_time": utc(end_ts),
            "duration_sec": round(end_ts - start_ts, 1),
            "bbox": list(best.face.box),
            "video": video,
            "seen_from": round(track.first_time, 2),
            "seen_to": round(track.last_time, 2),
            "video_time": round(best.video_time, 2),  # when the best photo was taken
            "image": image,  # the person's one photo (UNSURE: the photo in crops/unsure/)
            "profile": profile,  # the person's one photo ("" for UNSURE)
            "new_profile": new_profile,  # True = photo saved now (first time seen)
            "quality": round(best.quality, 3),  # 0..1, see src/faces/quality.py
            "face_px": best.face.size,
            "det_score": round(best.face.score, 3),
            "samples": len(track.samples),
            # A = early live guess, B = this final decision. changed = B corrected A
            "early_guess": None if early is None else
            {"status": early.status, "face_id": early.face_id or None},
            "changed": changed,
            "templates": match.template,  # e.g. "added 3/5", "replaced 5/5", "kept 5/5"
        }
        with _jsonl_lock, open(self.out_dir / "faces.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        sim = "-" if match.similarity is None else f"{match.similarity:.2f}"
        log.info("FACE %-5s id=%d sim=%s %s seen %.1f-%.1fs, q=%.2f, templates=%s%s%s -> %s",
                 match.status.upper(), match.face_id, sim, video, track.first_time,
                 track.last_time, best.quality, match.template or "-",
                 ", photo saved" if new_profile else "",
                 "  (early guess corrected)" if changed else "", folder.name)
        return rec
