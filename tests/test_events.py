import pytest

from src.core.types import CrossingEvent
from src.counting.events import BadEvent, CountEvent

CROSSING = CrossingEvent("cam1", "E1", 7, "in", 120, 1764100000.1234)


def test_from_crossing_and_round_trip():
    e = CountEvent.from_crossing(CROSSING, "site1")
    assert e.event_id == "cam1:E1:7:in:1764100000123"
    back = CountEvent.from_fields(e.to_fields())
    assert back.event_id == e.event_id
    assert (back.camera_id, back.line_id, back.direction, back.track_id) == ("cam1", "E1", "in", 7)
    assert abs(back.ts - e.ts) < 0.001


def test_same_crossing_gives_same_id():
    a = CountEvent.from_crossing(CROSSING, "site1")
    b = CountEvent.from_crossing(CROSSING, "site1")
    assert a.event_id == b.event_id


def test_bytes_fields_from_redis():
    fields = {k.encode(): v.encode() for k, v in
              CountEvent.from_crossing(CROSSING, "site1").to_fields().items()}
    assert CountEvent.from_fields(fields).direction == "in"


@pytest.mark.parametrize("change", [
    {"direction": "sideways"},
    {"track_id": "abc"},
    {"ts": "yesterday"},
    {"camera_id": ""},
])
def test_bad_values_rejected(change):
    fields = CountEvent.from_crossing(CROSSING, "site1").to_fields() | change
    with pytest.raises(BadEvent):
        CountEvent.from_fields(fields)


def test_missing_field_rejected():
    fields = CountEvent.from_crossing(CROSSING, "site1").to_fields()
    del fields["line_id"]
    with pytest.raises(BadEvent):
        CountEvent.from_fields(fields)
