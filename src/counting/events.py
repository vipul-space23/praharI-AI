"""The event message that travels camera -> Redis Stream -> counting service.

Redis Stream entries are flat string maps, so every field is a string on the wire.
``event_id`` is built from the crossing itself, so if the publisher sends the same
crossing twice (retry after a timeout) it has the same id and is counted once.
"""

from dataclasses import asdict, dataclass

from src.core.types import CrossingEvent, Direction

SCHEMA_VERSION = "1"


class BadEvent(ValueError):
    """A stream entry that cannot be turned into a CountEvent."""


@dataclass(frozen=True)
class CountEvent:
    event_id: str
    site_id: str
    camera_id: str
    line_id: str
    direction: Direction
    track_id: int
    ts: float  # unix seconds when the person crossed

    @classmethod
    def from_crossing(cls, e: CrossingEvent, site_id: str) -> "CountEvent":
        return cls(
            event_id=make_event_id(e.camera_id, e.line_id, e.track_id, e.direction, e.timestamp),
            site_id=site_id,
            camera_id=e.camera_id,
            line_id=e.line_id,
            direction=e.direction,
            track_id=e.track_id,
            ts=e.timestamp,
        )

    def to_fields(self) -> dict[str, str]:
        fields = {k: str(v) for k, v in asdict(self).items()}
        fields["ts"] = f"{self.ts:.3f}"
        fields["v"] = SCHEMA_VERSION
        return fields

    @classmethod
    def from_fields(cls, fields: dict) -> "CountEvent":
        f = {_s(k): _s(v) for k, v in fields.items()}
        try:
            direction = f["direction"]
            if direction not in ("in", "out"):
                raise BadEvent(f"direction must be in/out, got {direction!r}")
            event = cls(
                event_id=f["event_id"],
                site_id=f["site_id"],
                camera_id=f["camera_id"],
                line_id=f["line_id"],
                direction=direction,  # type: ignore[arg-type]
                track_id=int(f["track_id"]),
                ts=float(f["ts"]),
            )
        except KeyError as exc:
            raise BadEvent(f"missing field {exc}") from exc
        except ValueError as exc:
            if isinstance(exc, BadEvent):
                raise
            raise BadEvent(str(exc)) from exc
        if not all((event.event_id, event.site_id, event.camera_id, event.line_id)):
            raise BadEvent("empty id field")
        return event


def make_event_id(camera_id: str, line_id: str, track_id: int, direction: str, ts: float) -> str:
    return f"{camera_id}:{line_id}:{track_id}:{direction}:{int(ts * 1000)}"


def _s(v: object) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)
