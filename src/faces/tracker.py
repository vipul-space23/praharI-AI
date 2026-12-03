"""Follow each face from frame to frame, so one person walking past = ONE decision.

Without this, a person visible for 10 s would be checked 300 times. With it:
  - a face in the next frame that overlaps / is close to a track continues that track
  - each track collects face samples (a small face picture each) from the moment the
    person appears until they leave
  - every sample gets a quality score (src/faces/quality.py)
  - once it has ``min_samples`` big enough faces it is READY: early guess new / known
    (only shown live, nothing saved yet)
  - a track not seen for ``max_missing`` processed frames is FINISHED: the final decision
    uses the best 5 faces of the whole visit, and the photos are saved

Saving work (ArcFace is the slow part): once a track is decided and already has
``enough`` faces, ArcFace runs on a new face ONLY if that face can beat the worst of the
track's best ``enough`` (checked with the cheap pre-quality, before ArcFace). Other faces
just move the box along. Example: a person standing still for 30 s gets ArcFace maybe
8 times instead of 150.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.faces.engine import Face
from src.faces.quality import pre_quality, quality

PAD = 0.4  # face picture = box + 40% on each side (hair, chin: easier to recognise by eye)


def crop(image: np.ndarray, box: tuple[int, int, int, int], pad: float = PAD) -> np.ndarray:
    """The face with some margin, cut out of the frame (a copy, so the frame can be freed)."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return image[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)].copy()


def sharpness(image: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """How sharp the face is (variance of edges). Motion blur / out of focus = low number."""
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    face = image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if face.size == 0:
        return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """How much two boxes overlap: 0 = not at all, 1 = the same box."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def centre_gap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Distance between box centres, in box sizes (1.0 = one face width apart)."""
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    size = max(1, min(a[2] - a[0], a[3] - a[1]))
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / size


@dataclass
class Sample:
    face: Face
    pic: np.ndarray  # small face picture (crop with margin), not the whole frame
    video_time: float  # seconds into the video
    sharp: float = 0.0  # see sharpness()
    quality: float = 0.0  # 0..1, see src/faces/quality.py


@dataclass
class FaceTrack:
    track_id: int
    last_box: tuple[int, int, int, int]
    missing: int = 0
    samples: list[Sample] = field(default_factory=list)  # in time order
    decided: bool = False  # True after the early guess was made
    result: object = None  # early guess from the matcher (set by the caller)
    first_wall: float | None = None  # real clock (time.time()) when first seen
    last_wall: float | None = None  # real clock when last seen
    frames_seen: int = 0  # frames this face was found in (also those without ArcFace)
    seen_from: float | None = None  # video time of the FIRST frame this face was found in
    seen_to: float | None = None  # video time of the LAST frame this face was found in
    # (samples may skip frames where ArcFace was not needed; these two never skip)
    stored_id: int = 0  # > 0 = stored as a NEW person while still on screen (early store)
    stored_sim: float | None = None  # best similarity at that moment

    @property
    def first_time(self) -> float:
        return self.samples[0].video_time if self.samples else 0.0

    @property
    def last_time(self) -> float:
        return self.samples[-1].video_time if self.samples else 0.0

    def top(self, n: int = 5) -> list[Sample]:
        """The n highest-quality faces (used for the 512 numbers: better faces, fewer mistakes)."""
        return sorted(self.samples, key=lambda s: s.quality, reverse=True)[:n]

    def best_photo(self) -> Sample:
        return max(self.samples, key=lambda s: s.quality)

    def photos(self, n: int = 5, min_gap_s: float = 1.0) -> list[Sample]:
        """Best n photos that are at least min_gap_s apart (not 5 copies of the same second).
        Take the best; then the next best that is far enough in time from all picked; repeat.
        If the person was visible too short for n such photos, fewer are returned.
        Returned in time order."""
        picked: list[Sample] = []
        for s in sorted(self.samples, key=lambda s: s.quality, reverse=True):
            if all(abs(s.video_time - p.video_time) >= min_gap_s for p in picked):
                picked.append(s)
                if len(picked) == n:
                    break
        return sorted(picked, key=lambda s: s.video_time)


class FaceTracker:
    def __init__(self, min_samples: int = 3, min_face_px: int = 20, max_missing: int = 5,
                 max_samples: int = 60, enough: int = 5):
        self.min_samples = min_samples  # good faces needed before deciding
        self.min_face_px = min_face_px  # smaller faces are followed but not used to decide
        self.max_missing = max_missing  # processed frames a face may be hidden
        self.max_samples = max_samples  # memory limit per track (thinned evenly, see _add)
        self.enough = enough  # decided + this many faces: ArcFace only for better faces
        self.tracks: list[FaceTrack] = []
        self.finished: list[FaceTrack] = []  # left the picture: caller takes them (pop_finished)
        self.arcface_skipped = 0  # faces that did not need ArcFace (for the summary)
        self._embed: Callable[[np.ndarray, Face], Face] | None = None
        self._wall: float | None = None
        self._next_id = 1

    def update(self, faces: list[Face], image: np.ndarray, video_time: float,
               embed: Callable[[np.ndarray, Face], Face] | None = None,
               wall: float | None = None) -> list[FaceTrack]:
        """Feed one processed frame. Returns tracks that just became READY to decide.
        Tracks that left the picture go to ``finished``.
        ``embed`` = engine.embed: faces come without 512 numbers and ArcFace is run here,
        only when needed. None = faces already have their numbers.
        ``wall`` = real clock time of this frame (time.time()), for start/end time."""
        self._embed = embed
        self._wall = wall
        unmatched = list(range(len(faces)))
        for t in self.tracks:  # greedy: each track takes its best-fitting face
            best, best_score = None, 0.0
            for i in unmatched:
                o = iou(t.last_box, faces[i].box)
                score = o if o > 0.1 else (0.05 if centre_gap(t.last_box, faces[i].box) < 1.5 else 0)
                if score > best_score:
                    best, best_score = i, score
            if best is None:
                t.missing += 1
                continue
            unmatched.remove(best)
            self._add(t, faces[best], image, video_time)
        for i in unmatched:  # faces nobody claimed = new tracks
            t = FaceTrack(self._next_id, faces[i].box)
            self._next_id += 1
            self._add(t, faces[i], image, video_time)
            self.tracks.append(t)
        self.finished += [t for t in self.tracks if t.missing > self.max_missing]
        self.tracks = [t for t in self.tracks if t.missing <= self.max_missing]
        return [t for t in self.tracks if not t.decided and self.good(t) >= self.min_samples]

    def pop_finished(self) -> list[FaceTrack]:
        done, self.finished = self.finished, []
        return done

    def close_all(self) -> list[FaceTrack]:
        """End of the video: every track still open is finished now."""
        done = self.pop_finished() + self.tracks
        self.tracks = []
        return done

    def good(self, t: FaceTrack) -> int:
        return sum(1 for s in t.samples if s.face.size >= self.min_face_px)

    def _needs_arcface(self, t: FaceTrack, pre: float) -> bool:
        """Is running ArcFace on this face worth it?"""
        if not t.decided or len(t.samples) < self.enough:
            return True  # still learning this person
        worst_of_best = t.top(self.enough)[-1].quality
        # full quality = pre-quality x ArcFace part (<= 1), so it can never beat
        # worst_of_best unless the pre-quality already does
        return pre > worst_of_best

    def _add(self, t: FaceTrack, face: Face, image: np.ndarray, video_time: float) -> None:
        t.last_box, t.missing = face.box, 0  # the box always moves along (cheap)
        t.frames_seen += 1
        t.seen_from = video_time if t.seen_from is None else t.seen_from
        t.seen_to = video_time
        if self._wall is not None:
            t.first_wall = self._wall if t.first_wall is None else t.first_wall
            t.last_wall = self._wall
        pic = crop(image, face.box)
        sharp = sharpness(image, face.box)
        if face.embedding is None:
            if self._embed is None:
                raise ValueError("face has no embedding and no embed function was given")
            if not self._needs_arcface(t, pre_quality(face, pic, sharp)):
                self.arcface_skipped += 1
                return  # nothing new to learn from this face
            self._embed(image, face)
        t.samples.append(Sample(face, pic, video_time, sharp, quality(face, pic, sharp)))
        if len(t.samples) > self.max_samples:
            # memory limit: keep the best half by quality, still in time order
            keep = set(map(id, sorted(t.samples, key=lambda s: s.quality,
                                      reverse=True)[:self.max_samples // 2]))
            t.samples = [s for s in t.samples if id(s) in keep]
