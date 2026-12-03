from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.config import AppConfig, LineConfig, ZoneConfig, load_config, save_shapes

LINE = {"id": "E1", "a": [0.1, 0.5], "b": [0.9, 0.5], "in_point": [0.5, 0.8]}


def make(cameras, **extra) -> AppConfig:
    return AppConfig(cameras=cameras, **extra)


def test_real_config_file_is_valid():
    cfg = load_config(Path("config/cameras.yaml"))
    assert cfg.enabled_cameras


def test_defaults_and_camera_lookup():
    cfg = make([{"id": "c1", "source": "a.mp4", "lines": [LINE]}])
    assert cfg.camera("c1").lines[0].role == "both"
    assert cfg.counting_for(cfg.camera("c1")) is cfg.counting
    with pytest.raises(KeyError):
        cfg.camera("nope")


def test_count_point_default_bad_value_and_override():
    cfg = make([{"id": "c1", "source": "a.mp4"},
                {"id": "c2", "source": "b.mp4", "counting": {"count_point": "center"}}],
               counting={"count_point": "bottom"})
    assert AppConfig(cameras=[]).counting.count_point == "center"  # default = old behaviour
    assert cfg.counting_for(cfg.camera("c1")).count_point == "bottom"  # global setting
    assert cfg.counting_for(cfg.camera("c2")).count_point == "center"  # camera's own wins
    with pytest.raises(ValidationError):
        make([{"id": "c1", "source": "a.mp4"}], counting={"count_point": "botom"})


def test_per_camera_counting_override():
    cfg = make([{"id": "c1", "source": "a.mp4", "counting": {"min_distance_px": 30}}])
    assert cfg.counting_for(cfg.camera("c1")).min_distance_px == 30


def test_disabled_cameras_are_skipped():
    cfg = make([{"id": "c1", "source": "a"}, {"id": "c2", "source": "b", "enabled": False}])
    assert [c.id for c in cfg.enabled_cameras] == ["c1"]


def test_duplicate_camera_ids_rejected():
    with pytest.raises(ValidationError):
        make([{"id": "c1", "source": "a"}, {"id": "c1", "source": "b"}])


def test_duplicate_line_ids_rejected():
    with pytest.raises(ValidationError):
        make([{"id": "c1", "source": "a", "lines": [LINE, LINE]}])


def test_line_points_must_be_fractions():
    with pytest.raises(ValidationError):
        LineConfig(a=(640, 300), b=(0.5, 0.5), in_point=(0.1, 0.1))


def test_source_env_vars_expanded(monkeypatch):
    monkeypatch.setenv("CAM_PASS", "s3cret")
    cfg = make([{"id": "c1", "source": "rtsp://admin:${CAM_PASS}@10.0.0.5/stream"}])
    assert cfg.camera("c1").resolved_source == "rtsp://admin:s3cret@10.0.0.5/stream"
    assert "${CAM_PASS}" in cfg.camera("c1").source  # password not stored in the model




def test_unknown_keys_rejected():
    with pytest.raises(ValidationError):
        make([{"id": "c1", "source": "a"}], tracker={"distance_threshold": 50})  # old flat format



def test_zone_needs_three_points_and_0_to_1():
    with pytest.raises(ValidationError):
        ZoneConfig(points=[(0.1, 0.1), (0.2, 0.2)])
    with pytest.raises(ValidationError):
        ZoneConfig(points=[(0.1, 0.1), (0.2, 0.2), (1.5, 0.2)])


def test_duplicate_zone_ids_rejected():
    z = {"id": "Z1", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}
    with pytest.raises(ValidationError):
        make([{"id": "c1", "source": "a", "zones": [z, z]}])


def test_save_shapes_replaces_lines_and_zones(tmp_path):
    path = tmp_path / "cameras.yaml"
    path.write_text(yaml.safe_dump({"max_width": 960, "cameras": [
        {"id": "c1", "source": "a.mp4", "lines": [LINE]},
        {"id": "c2", "source": "b.mp4"},
    ]}))
    tri = [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5)]
    line = LineConfig(id="E2", a=(0.2, 0.2), b=(0.3, 0.3), in_point=(0.9, 0.1), role="exit_only")
    save_shapes("c1", [line], [ZoneConfig(id="Z1", points=tri), ZoneConfig(id="Z2", points=tri)], path)
    cfg = load_config(path)
    assert [ln.id for ln in cfg.camera("c1").lines] == ["E2"]  # old E1 replaced
    assert cfg.camera("c1").lines[0].role == "exit_only"
    assert [z.id for z in cfg.camera("c1").zones] == ["Z1", "Z2"]
    assert cfg.camera("c2").lines == [] and cfg.max_width == 960  # rest untouched

    save_shapes("c1", [], [], path)  # remove everything
    assert load_config(path).camera("c1").zones == []


def test_save_shapes_unknown_camera(tmp_path):
    path = tmp_path / "cameras.yaml"
    path.write_text(yaml.safe_dump({"cameras": [{"id": "c1", "source": "a.mp4"}]}))
    with pytest.raises(KeyError):
        save_shapes("zz", [], [], path)
