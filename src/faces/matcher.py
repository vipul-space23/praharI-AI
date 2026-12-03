"""Recognition: compare one face's 512 numbers (vector) with every vector in the database
(each person has up to 5 vectors; the best-matching one counts).

ArcFace vectors have length 1, so "how alike" = dot product (cosine similarity):
    same person, different photo   about 0.4 .. 0.8
    different people               about -0.1 .. 0.25

TWO lines, not one (one line makes duplicates: a blurry known face scores 0.35 -> stored again):
    best >= FOUND_AT (0.45)          -> DETECTED  same person: no new person, log "seen"
    NEW_BELOW (0.30) .. FOUND_AT     -> UNSURE    maybe them: NOTHING stored, logged with a
                                                  photo so a human can check later
    best <  NEW_BELOW, or db empty   -> NOT_FOUND new person: stored with a new face id

Example: a man seen before turns his head -> 0.38 -> UNSURE (not a 2nd person).
Next time he looks at the camera -> 0.80 -> DETECTED.
"""

from dataclasses import dataclass

import numpy as np

from src.faces.db import MAX_TEMPLATES, FaceDB

FOUND_AT = 0.45  # >= this: same person. Raise if different people get mixed up
NEW_BELOW = 0.30  # < this: new person. Lower if strangers land in UNSURE too often
THRESHOLD = FOUND_AT  # old name, kept so old commands still work

# (found_at, new_below) per model. R100 (antelopev2) on clear faces is more sure of itself,
# so its lines are higher. Check them on your own footage.
LINES = {
    "buffalo_l": (0.45, 0.30),
    "antelopev2": (0.50, 0.40),
}


def lines_for(model: str) -> tuple[float, float]:
    return LINES.get(model, (FOUND_AT, NEW_BELOW))

NOT_FOUND = "not_found"  # not in the database yet -> stored as a new person
DETECTED = "detected"  # found in the database -> recognised
UNSURE = "unsure"  # close but not sure -> nothing stored, logged for checking


@dataclass(frozen=True)
class Match:
    status: str  # NOT_FOUND, DETECTED or UNSURE
    face_id: int  # DETECTED: the person. UNSURE: who it MIGHT be. 0 = nothing stored
    similarity: float | None  # best similarity found (None = database was empty)
    template: str = ""  # what happened to the person's vectors, e.g. "added 3/5", "kept 5/5"

    @property
    def detected(self) -> bool:
        return self.status == DETECTED

    @property
    def unsure(self) -> bool:
        return self.status == UNSURE


def normalise(v: np.ndarray) -> np.ndarray:
    return (v / max(float(np.linalg.norm(v)), 1e-9)).astype(np.float32)


def best_match(embedding: np.ndarray, ids: list[int],
               matrix: np.ndarray) -> tuple[int | None, float | None]:
    """Most similar face in the matrix: (id, similarity), or (None, None) if empty."""
    if not ids:
        return None, None
    sims = matrix @ embedding  # one number per stored face
    i = int(np.argmax(sims))
    return ids[i], float(sims[i])


class FaceMatcher:
    def __init__(self, db: FaceDB, found_at: float = FOUND_AT, new_below: float = NEW_BELOW):
        if new_below > found_at:
            raise ValueError(f"new_below ({new_below}) must be <= found_at ({found_at})")
        self.db = db
        self.found_at = found_at
        self.new_below = new_below

    def _status(self, face_id: int | None, sim: float | None) -> str:
        if face_id is None or sim < self.new_below:
            return NOT_FOUND
        return DETECTED if sim >= self.found_at else UNSURE

    def peek(self, embedding: np.ndarray) -> Match:
        """Guess WITHOUT changing the database (early live label)."""
        face_id, sim = best_match(normalise(embedding), *self.db.all_embeddings())
        status = self._status(face_id, sim)
        return Match(status, 0 if status == NOT_FOUND else face_id, sim)

    def match(self, embedding: np.ndarray, video: str = "", allow_new: bool = True,
              quality: float = 0.0, learn: bool = True,
              counted: set[int] | frozenset[int] = frozenset()) -> Match:
        """FINAL decision, and update the database:
        DETECTED  -> keep this vector only if the person has < 5, or it is clearly better
                     than their worst one (see FaceDB.update_face). Never averaged.
        UNSURE    -> database not changed (face_id = who it might be)
        NOT_FOUND -> store this vector as a new person
                     (only if allow_new; else face_id 0 = ignored, nothing stored)
        quality = 0..1 score of this visit's best photo (src/faces/quality.py).
        learn=False: face not clear -> never added to the person's vectors.
        counted = people whose visit was already counted in this camera run (times_seen
                  goes up once per run, not once per piece of track)."""
        embedding = normalise(embedding)
        with self.db.lock:  # look + store as one step: two cameras can't both add the same person
            face_id, sim = best_match(embedding, *self.db.all_embeddings())
            status = self._status(face_id, sim)
            if status == DETECTED:
                action, _ = self.db.update_face(face_id, embedding, quality, camera=video,
                                                count_visit=face_id not in counted,
                                                add_vector=learn)
                return Match(DETECTED, face_id, sim, self._template_text(action, face_id))
            if status == UNSURE:
                return Match(UNSURE, face_id, sim)
            if not allow_new:
                return Match(NOT_FOUND, 0, sim)
            new_id = self.db.add_face(embedding, video=video, quality=quality)
            return Match(NOT_FOUND, new_id, sim, self._template_text("added", new_id))

    def store_if_new(self, embedding: np.ndarray, video: str = "",
                     quality: float = 0.0) -> Match:
        """LIVE, person still on screen: if nobody in the db looks like them, store them NOW
        (so other cameras can find them at once, e.g. the next floor).
        DETECTED / UNSURE: database NOT changed here (decided when the person leaves)."""
        embedding = normalise(embedding)
        with self.db.lock:  # look + store as one step: two cameras can't both add the same person
            face_id, sim = best_match(embedding, *self.db.all_embeddings())
            status = self._status(face_id, sim)
            if status != NOT_FOUND:
                return Match(status, face_id, sim)
            new_id = self.db.add_face(embedding, video=video, quality=quality)
            return Match(NOT_FOUND, new_id, sim, self._template_text("added", new_id))

    def confirm_new(self, face_id: int, embedding: np.ndarray, quality: float = 0.0,
                    similarity: float | None = None, video: str = "",
                    learn: bool = True) -> Match:
        """A person stored as NEW by this camera has LEFT (or another piece of their track
        ended): add the best vector of the visit (better than the first frames, only if
        clear). Same visit, so times_seen stays. Result stays NOT_FOUND (= new here)."""
        with self.db.lock:
            action, _ = self.db.update_face(face_id, normalise(embedding), quality,
                                            camera=video, count_visit=False, add_vector=learn)
            return Match(NOT_FOUND, face_id, similarity, self._template_text(action, face_id))

    def _template_text(self, action: str, face_id: int) -> str:
        return f"{action} {self.db.template_count(face_id)}/{MAX_TEMPLATES}"
