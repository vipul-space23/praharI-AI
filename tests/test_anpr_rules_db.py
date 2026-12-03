import pytest
from pydantic import ValidationError

from src.anpr import db
from src.anpr.config import AnprCamera, AnprConfig, load_anpr_config
from src.anpr.plate_rules import check_plate, clean_text, fix_by_position, is_valid
from src.anpr.config import NoPlateAlarm, Relink
from src.anpr.run_anpr import (accept_read, choose_camera, clear_view_problem, ended_tracks, overlap_part,
                               pick_best, plate_check, predict_box, relink_match, video_time)


# ---- plate rules ----
def test_clean_text():
    assert clean_text("ka-02 mn.1828") == "KA02MN1828"
    assert clean_text("IND KA02MN1828") == "KA02MN1828"


def test_valid_formats():
    assert is_valid("MH12AB1234")
    assert is_valid("KA01M5678")
    assert is_valid("DL3CAB1234")
    assert is_valid("22BH1234AA")
    assert not is_valid("XA02NH7256")   # XA is not a state code
    assert is_valid("TG09AB1234")       # Telangana new code (2024)
    assert is_valid("TS09AB1234")       # Telangana old code, older vehicles
    assert not is_valid("KA02MN182G")   # letter in the last 4


def test_fix_letter_in_digit_place():
    assert fix_by_position("KA02MN182G") == "KA02MN1826"
    assert fix_by_position("MH12A81234") == "MH12AB1234"  # 8 at a letter place -> B
    assert fix_by_position("MHI2AB1234") == "MH12AB1234"  # I at a digit place -> 1


def test_check_plate_status():
    assert check_plate("KA 02 MM 9091") == ("KA02MM9091", "ok")
    assert check_plate("KA02MN 182G") == ("KA02MN1826", "ok")
    assert check_plate("XA02NH7256")[1] == "partial"
    assert check_plate("") == ("", "unreadable")


# ---- voting / timing ----
def test_vote_picks_text_with_most_confidence():
    reads = [("KA02MN1828", "ok", 0.9, 0), ("KA02MN1826", "ok", 0.95, 1), ("KA02MN1828", "ok", 0.8, 2)]
    assert pick_best(reads)[0] == "KA02MN1828"  # 0.9 + 0.8 beats 0.95


def test_vote_falls_back_to_partial():
    assert pick_best([("XA02NH7256", "partial", 0.96, 0), ("", "unreadable", 0.0, 1)])[0] == "XA02NH7256"
    assert pick_best([("", "unreadable", 0.0, 0)]) is None


def test_video_time():
    assert video_time(12.4) == "00:00:12.4"
    assert video_time(3725) == "01:02:05.0"


def test_vehicle_leaves_after_timeout():
    assert ended_tracks({5: 10.0, 6: 11.5}, now=12.2, timeout=2.0) == [5]
    assert ended_tracks({5: 10.0}, now=11.0, timeout=2.0) == []


# ---- reads over many frames ----
def test_accept_read_filters_low_conf_and_short():
    assert accept_read("KA02MN1828", 0.91, 0.6, 6)
    assert not accept_read("KA0", 0.95, 0.6, 6)          # too short = junk
    assert not accept_read("KA02MN1828", 0.4, 0.6, 6)    # not confident enough


def test_partial_tie_prefers_longer():
    assert pick_best([("XA02NH725", "partial", 0.9, 0), ("XA02NH7256", "partial", 0.9, 1)])[0] == "XA02NH7256"


# ---- re-linking a lost vehicle ----
def _same(a, b):
    return 1.0 if a == b else 0.0


def test_predict_box():
    assert predict_box((100, 100, 200, 200), (50, 0), 2.0) == (200, 100, 300, 200)


def test_relink_same_vehicle_gets_old_id():
    lost = [(7, (500, 300, 900, 600), "car", "red")]
    assert relink_match((560, 310, 950, 610), "truck", "red", lost, Relink(), _same) == 7  # car/truck swap ok


def test_relink_rejects_different_vehicle():
    lost = [(7, (500, 300, 900, 600), "car", "red")]
    r = Relink()
    assert relink_match((560, 310, 950, 610), "car", "blue", lost, r, _same) is None        # other colour
    assert relink_match((1500, 300, 1900, 600), "car", "red", lost, r, _same) is None       # too far
    assert relink_match((560, 310, 700, 420), "car", "red", lost, r, _same) is None         # much smaller
    assert relink_match((560, 310, 950, 610), "motorcycle", "red", lost, r, _same) is None  # other type


# ---- no-plate alarm ----
A = NoPlateAlarm()
FRAME = (1920, 1080)
CAR = (500, 300, 900, 600)  # 400 x 300, well inside the frame, front view


def test_overlap_part():
    assert overlap_part(CAR, []) == 0.0
    assert overlap_part(CAR, [(700, 300, 900, 600)]) == pytest.approx(0.5)  # right half covered


def test_clear_view():
    assert clear_view_problem(CAR, "car", 200, [], FRAME, A) == ""
    assert clear_view_problem((500, 300, 600, 400), "car", 200, [], FRAME, A) == "far"
    assert clear_view_problem((0, 300, 400, 600), "car", 200, [], FRAME, A) == "cut_off"
    assert clear_view_problem((500, 300, 1300, 600), "car", 200, [], FRAME, A) == "side_view"
    assert clear_view_problem(CAR, "car", 200, [(700, 300, 900, 600)], FRAME, A) == "blocked"
    assert clear_view_problem(CAR, "car", 10, [], FRAME, A) == "blurry"


def test_plate_check():
    assert plate_check(True, 0, 0.9, A) == "has_plate"
    assert plate_check(False, 10, 0.0, A) == "no_plate"       # seen clearly, nothing plate-like -> warning
    assert plate_check(False, 2, 0.0, A) == "not_checked"     # not enough clear frames
    assert plate_check(False, 10, 0.3, A) == "not_checked"    # weak plate hint -> probably hidden/dirty plate


# ---- config ----
def test_camera_is_off_by_default():
    cam = AnprCamera(id="cam9", source="rtsp://x")
    assert cam.enabled is False
    assert not cam.is_file


def test_typo_in_config_is_an_error():
    with pytest.raises(ValidationError):
        AnprConfig(cameras=[{"id": "cam1", "source": "a.mp4", "enabeld": True}])


def test_duplicate_camera_ids_rejected():
    with pytest.raises(ValidationError):
        AnprConfig(cameras=[{"id": "cam1", "source": "a.mp4"}, {"id": "cam1", "source": "b.mp4"}])


def test_choose_camera():
    cfg = AnprConfig(cameras=[{"id": "cam1", "source": "a.mp4", "enabled": True},
                              {"id": "cam2", "source": "rtsp://x"}])
    assert choose_camera(cfg, None).id == "cam1"          # the only one ON
    with pytest.raises(SystemExit):
        choose_camera(cfg, "cam2")                         # OFF


def test_real_config_file_loads():
    cfg = load_anpr_config()
    assert cfg.cameras  # config/anpr.yaml has at least one camera


# ---- database ----
def test_db_insert_and_reset(tmp_path):
    con = db.connect(tmp_path / "t.db")
    row = {"camera_id": "cam1", "camera_name": "Gate", "source": "data/x.mp4", "track_id": 1,
           "vehicle_type": "car", "plate_text": "KA02MM9091", "status": "ok", "captured_at": "2026-12-01 10:00:00"}
    db.insert_read(con, row)
    db.insert_read(con, {**row, "camera_id": "cam2"})
    assert db.delete_camera_rows(con, "cam1") == 1  # only cam1 rows removed
    assert con.execute("SELECT camera_id FROM plate_reads").fetchone()[0] == "cam2"


def test_db_same_plate_found_and_updated(tmp_path):
    con = db.connect(tmp_path / "t.db")
    row = {"camera_id": "cam1", "plate_text": "KA02MM9091", "status": "ok", "ocr_conf": 0.7,
           "captured_at": "2026-12-01 10:00:00"}
    rid = db.insert_read(con, row)
    same = db.find_recent_plate(con, "cam1", "KA02MM9091", "2026-12-01 09:59:40")
    assert same["id"] == rid
    assert db.find_recent_plate(con, "cam1", "KA02MM9091", "2026-12-01 10:00:30") is None  # too old
    db.update_read(con, rid, {**row, "ocr_conf": 0.95})
    assert con.execute("SELECT ocr_conf FROM plate_reads").fetchone()[0] == 0.95
    assert con.execute("SELECT COUNT(*) FROM plate_reads").fetchone()[0] == 1


def test_db_adds_new_columns_to_existing_db(tmp_path):
    import sqlite3
    p = tmp_path / "prev.db"
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE plate_reads (id INTEGER PRIMARY KEY, camera_id TEXT, source TEXT, plate_text TEXT, "
              "status TEXT, captured_at TEXT)")
    c.execute("INSERT INTO plate_reads (camera_id, status, captured_at) VALUES ('cam1', 'ok', 'x')")
    c.commit()
    c.close()
    con = db.connect(p)
    cols = {r[1] for r in con.execute("PRAGMA table_info(plate_reads)")}
    assert {"plate_check", "clear_frames", "plate_hint"} <= cols
    assert con.execute("SELECT COUNT(*) FROM plate_reads").fetchone()[0] == 1  # old row kept


def test_old_db_layout_gives_clear_message(tmp_path):
    import sqlite3
    p = tmp_path / "old.db"
    sqlite3.connect(p).execute("CREATE TABLE plate_reads (id INTEGER, video_file TEXT)").connection.commit()
    with pytest.raises(SystemExit):
        db.connect(p)
