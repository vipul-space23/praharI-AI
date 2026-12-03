"""Daily counts in Redis. All writes go through update_counts.lua (atomic + deduped).

Keys, one set per site per day (day = local date in the site's timezone):
    pc:{site}:{day}:totals   hash  in, out, inside, peak, peak_ts, underflow, last_event_ts
    pc:{site}:{day}:lines    hash  "{camera}:{line}:in" / ":out" -> count
    pc:{site}:{day}:seen     set   event ids already counted
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import redis

from src.counting.events import CountEvent

LUA_PATH = Path(__file__).with_name("update_counts.lua")


@dataclass(frozen=True)
class ApplyResult:
    applied: bool  # False = duplicate, nothing changed
    inside: int
    total_in: int
    total_out: int
    peak: int


@dataclass
class DayCounts:
    site_id: str
    day: str
    total_in: int = 0
    total_out: int = 0
    inside: int = 0
    peak: int = 0
    peak_ts: float | None = None
    underflow: int = 0
    last_event_ts: float | None = None
    lines: dict[str, dict[str, int]] = field(default_factory=dict)  # "cam:line" -> {in, out}


class CountStore:
    def __init__(self, client: redis.Redis, site_id: str, timezone: str = "Asia/Kolkata",
                 keep_days: int = 35):
        self.r = client
        self.site_id = site_id
        self.tz = ZoneInfo(timezone)
        self.ttl_seconds = keep_days * 86400
        self._update = self.r.register_script(LUA_PATH.read_text(encoding="utf-8"))

    # ---------- keys ----------

    def day_of(self, ts: float) -> str:
        return datetime.fromtimestamp(ts, self.tz).strftime("%Y-%m-%d")

    def today(self) -> str:
        return datetime.now(self.tz).strftime("%Y-%m-%d")

    def _keys(self, day: str) -> tuple[str, str, str]:
        base = f"pc:{self.site_id}:{day}"
        return f"{base}:totals", f"{base}:lines", f"{base}:seen"

    # ---------- write ----------

    def apply(self, event: CountEvent, affects_total: bool = True) -> ApplyResult:
        """Count one event, exactly once. Safe to call again with the same event."""
        keys = self._keys(self.day_of(event.ts))
        res = self._update(
            keys=list(keys),
            args=[event.event_id, event.direction, f"{event.camera_id}:{event.line_id}",
                  "1" if affects_total else "0", f"{event.ts:.3f}", self.ttl_seconds],
        )
        applied, inside, t_in, t_out, peak = (int(x) for x in res)
        return ApplyResult(bool(applied), inside, t_in, t_out, peak)

    # ---------- read ----------

    def get_counts(self, day: str | None = None) -> DayCounts:
        day = day or self.today()
        totals_key, lines_key, _ = self._keys(day)
        t = {_s(k): _s(v) for k, v in self.r.hgetall(totals_key).items()}
        lines: dict[str, dict[str, int]] = {}
        for k, v in self.r.hgetall(lines_key).items():
            cam_line, _, direction = _s(k).rpartition(":")
            lines.setdefault(cam_line, {"in": 0, "out": 0})[direction] = int(v)
        return DayCounts(
            site_id=self.site_id,
            day=day,
            total_in=int(t.get("in", 0)),
            total_out=int(t.get("out", 0)),
            inside=int(t.get("inside", 0)),
            peak=int(t.get("peak", 0)),
            peak_ts=float(t["peak_ts"]) if "peak_ts" in t else None,
            underflow=int(t.get("underflow", 0)),
            last_event_ts=float(t["last_event_ts"]) if "last_event_ts" in t else None,
            lines=lines,
        )


def _s(v: object) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)
