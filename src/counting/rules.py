"""Which events the service accepts, and whether they change the site total.

The camera side already applies line roles, but the service checks again: it is the
one place that decides what reaches the counts, whatever sent the event.
"""

from dataclasses import dataclass

from src.config import AppConfig
from src.counting.events import CountEvent


@dataclass(frozen=True)
class Decision:
    accept: bool
    affects_total: bool = False
    reason: str = ""


@dataclass(frozen=True)
class _LineRule:
    role: str
    counts_toward_total: bool


class Rules:
    def __init__(self, site_id: str, lines: dict[tuple[str, str], _LineRule]):
        self.site_id = site_id
        self.lines = lines

    @classmethod
    def from_config(cls, cfg: AppConfig) -> "Rules":
        lines = {
            (cam.id, ln.id): _LineRule(ln.role, ln.counts_toward_total)
            for cam in cfg.cameras
            for ln in cam.lines
        }
        return cls(cfg.site.id, lines)

    def decide(self, e: CountEvent) -> Decision:
        if e.site_id != self.site_id:
            return Decision(False, reason=f"wrong site {e.site_id!r}")
        rule = self.lines.get((e.camera_id, e.line_id))
        if rule is None:
            return Decision(False, reason=f"unknown line {e.camera_id}/{e.line_id}")
        if rule.role == "entry_only" and e.direction == "out":
            return Decision(False, reason="out on an entry-only line")
        if rule.role == "exit_only" and e.direction == "in":
            return Decision(False, reason="in on an exit-only line")
        return Decision(True, affects_total=rule.counts_toward_total)
