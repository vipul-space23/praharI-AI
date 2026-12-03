from src.config import AppConfig
from src.counting.events import CountEvent
from src.counting.rules import Rules

LINE = {"a": [0.1, 0.5], "b": [0.9, 0.5], "in_point": [0.5, 0.8]}
CFG = AppConfig(site={"id": "site1"}, cameras=[{
    "id": "cam1", "source": "x.mp4", "lines": [
        {"id": "DOOR", **LINE},
        {"id": "ENTRY", "role": "entry_only", **LINE},
        {"id": "EXIT", "role": "exit_only", **LINE},
        {"id": "AISLE", "counts_toward_total": False, **LINE},
    ],
}])
RULES = Rules.from_config(CFG)


def ev(line, direction="in", cam="cam1", site="site1"):
    return CountEvent("id", site, cam, line, direction, 1, 0.0)


def test_door_counts_both_ways():
    assert RULES.decide(ev("DOOR", "in")).affects_total
    assert RULES.decide(ev("DOOR", "out")).affects_total


def test_roles_enforced():
    assert RULES.decide(ev("ENTRY", "in")).accept
    assert not RULES.decide(ev("ENTRY", "out")).accept
    assert RULES.decide(ev("EXIT", "out")).accept
    assert not RULES.decide(ev("EXIT", "in")).accept


def test_inner_line_accepted_but_not_in_total():
    d = RULES.decide(ev("AISLE"))
    assert d.accept and not d.affects_total


def test_unknown_line_camera_or_site_rejected():
    assert "unknown line" in RULES.decide(ev("NOPE")).reason
    assert not RULES.decide(ev("DOOR", cam="cam9")).accept
    assert "wrong site" in RULES.decide(ev("DOOR", site="other")).reason
