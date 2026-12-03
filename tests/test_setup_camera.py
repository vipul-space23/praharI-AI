from src.config import LineConfig, ZoneConfig
from src.tools.setup_camera import Shape, in_sign, is_near, next_id, to_line_config, to_zone_config


def test_next_id_fills_gaps():
    assert next_id("E", []) == "E1"
    assert next_id("Z", ["Z1", "Z2"]) == "Z3"
    assert next_id("Z", ["Z1", "Z3"]) == "Z2"


def test_click_near_first_corner():
    assert is_near((100, 100), (110, 105))
    assert not is_near((100, 100), (130, 100))


def test_in_sign_flips_with_side():
    a, b = (0, 100), (200, 100)
    assert in_sign(a, b, (100, 150)) == -in_sign(a, b, (100, 50))


def test_new_line_saved_as_fractions():
    ln = to_line_config(Shape("E1", [(0, 50), (200, 50), (100, 90)]), 200, 100)
    assert (ln.a, ln.b, ln.in_point, ln.role) == ((0.0, 0.5), (1.0, 0.5), (0.5, 0.9), "both")


def test_moved_line_keeps_its_settings():
    old = LineConfig(id="E1", a=(0, 0), b=(1, 1), in_point=(1, 0), role="exit_only",
                     counts_toward_total=False)
    ln = to_line_config(Shape("E1", [(0, 50), (200, 50), (100, 90)], old), 200, 100)
    assert ln.role == "exit_only" and ln.counts_toward_total is False
    assert ln.a == (0.0, 0.5)


def test_moved_zone_keeps_its_settings():
    old = ZoneConfig(id="Z1", points=[(0, 0), (1, 0), (1, 1)], loiter_seconds=45)
    z = to_zone_config(Shape("Z1", [(0, 0), (100, 0), (100, 100), (0, 100)], old), 200, 100)
    assert z.loiter_seconds == 45 and len(z.points) == 4 and z.points[1] == (0.5, 0.0)
