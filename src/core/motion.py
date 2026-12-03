"""Motion check: is a track really moving, or is it a still object (poster, pole, mannequin)?

Each track remembers where it was first seen. Once its count point has moved at least
``min_move_px`` away from that spot, it is "moving" for the rest of its life (a person
who walks in and then stops still counts). Tracks that never move are never counted.
"""

from src.core.types import Point, Track


class MotionFilter:
    def __init__(self, min_move_px: float = 30.0, forget_after_frames: int = 300):
        self.min_move_px = min_move_px
        self.forget_after_frames = forget_after_frames
        self.first_pos: dict[int, Point] = {}
        self.last_seen: dict[int, int] = {}
        self.moving: set[int] = set()

    def update(self, tracks: list[Track], frame_no: int) -> set[int]:
        """Returns the IDs (of the given tracks) that are moving."""
        out: set[int] = set()
        for t in tracks:
            tid = t.track_id
            self.last_seen[tid] = frame_no
            if self.min_move_px <= 0:
                out.add(tid)  # 0 = motion check off
                continue
            start = self.first_pos.setdefault(tid, (t.x, t.y))
            if tid not in self.moving:
                dx, dy = t.x - start[0], t.y - start[1]
                if (dx * dx + dy * dy) ** 0.5 >= self.min_move_px:
                    self.moving.add(tid)
            if tid in self.moving:
                out.add(tid)

        if frame_no % 100 == 0:
            self._forget_old(frame_no)
        return out

    def _forget_old(self, frame_no: int) -> None:
        stale = [tid for tid, seen in self.last_seen.items()
                 if frame_no - seen > self.forget_after_frames]
        for tid in stale:
            self.last_seen.pop(tid, None)
            self.first_pos.pop(tid, None)
            self.moving.discard(tid)
