import os

import cv2
import numpy as np

from src.anpr import vehicle_sheeters as vs


def fake_reader_factory(answers: dict, calls: list):
    """Fake OCR: the photo's pixel value (0..255) picks the answer. Counts how often it is used."""
    def factory():
        def read(img):
            calls.append(1)
            return answers[int(img[0, 0, 0])]
        return read
    return factory


def write_photo(path, value):
    cv2.imwrite(str(path), np.full((40, 60, 3), value, dtype=np.uint8))


def test_read_typed():
    text = "MH 12 AB 1234  # white swift\n\n# comment only\nka-02-mn-1828\nMH12AB1234\n"
    assert vs.read_typed(text) == [("MH12AB1234", "MH 12 AB 1234"), ("KA02MN1828", "ka-02-mn-1828")]


def test_sync_add_keep_change_remove(tmp_path):
    folder = tmp_path / "list"
    folder.mkdir()
    con = vs.connect(tmp_path / "anpr.db")
    answers = {10: vs.PhotoRead("MH 12 AB 1234", 0.95, "MH12AB1234", "ok"),
               20: vs.PhotoRead("", 0.0, "", "not_found"),
               30: vs.PhotoRead("KA02MN1828", 0.9, "KA02MN1828", "ok")}
    calls = []
    factory = fake_reader_factory(answers, calls)

    write_photo(folder / "a.png", 10)
    write_photo(folder / "b.png", 20)
    assert vs.sync(con, folder, factory) == {"read": 2, "kept": 0, "removed": 0, "typed": 0}
    assert vs.wanted_plates(con) == ["MH12AB1234"]          # b.png not read -> not watched

    # nothing changed -> no OCR again
    assert vs.sync(con, folder, factory)["kept"] == 2
    assert len(calls) == 2

    # b.png replaced by a clearer photo, a.png deleted, a typed plate added
    write_photo(folder / "b.png", 30)
    os.utime(folder / "b.png", (1, 1))                      # make sure mtime differs
    (folder / "a.png").unlink()
    (folder / "plates.txt").write_text("DL3CAB1234\n", encoding="utf-8")
    assert vs.sync(con, folder, factory) == {"read": 1, "kept": 0, "removed": 1, "typed": 1}
    assert vs.wanted_plates(con) == ["DL3CAB1234", "KA02MN1828"]
    assert len(vs.list_rows(con)) == 2


def test_load_matcher_from_db(tmp_path):
    folder = tmp_path / "list"
    folder.mkdir()
    con = vs.connect(tmp_path / "anpr.db")
    (folder / "plates.txt").write_text("AE670S\n", encoding="utf-8")
    vs.sync(con, folder, lambda: None)
    m = vs.load_matcher(con)
    assert m.match("AE67OS").plate == "AE670S"


def make_watch(tmp_path, plates="AE670S\nA3K961\n", **kw):
    folder = tmp_path / "list"
    folder.mkdir(exist_ok=True)
    con = vs.connect(tmp_path / "anpr.db")
    (folder / "plates.txt").write_text(plates, encoding="utf-8")
    vs.sync(con, folder, lambda: None)
    clock = {"now": 0.0}
    w = vs.SheeterWatch(con, clock=lambda: clock["now"], **kw)
    return w, con, folder, clock


def test_watch_needs_two_reads_then_alerts_once(tmp_path):
    w, *_ = make_watch(tmp_path)
    h1 = w.on_read(20, "AE67OS", 1.0)
    assert (h1.match.plate, h1.match.diff, h1.hits, h1.alert) == ("AE670S", 1, 1, False)
    assert w.plate_of(20) is None                      # not red yet
    h2 = w.on_read(20, "AE670S", 1.4)
    assert (h2.hits, h2.alert) == (2, True)            # ALERT
    assert w.plate_of(20) == "AE670S"                  # red on screen now
    assert w.on_read(20, "AE670S", 1.8).alert is False  # same car: never again
    assert w.on_read(21, "ZZ9999", 2.0) is None


def test_watch_votes_are_per_vehicle(tmp_path):
    w, *_ = make_watch(tmp_path)
    w.on_read(20, "AE670S", 1.0)
    assert w.on_read(21, "AE670S", 1.1).alert is False  # other car: its own count (1/2)


def test_watch_new_id_same_visit_no_second_alert(tmp_path):
    w, *_ = make_watch(tmp_path, realert_seconds=60)
    w.on_read(20, "AE670S", 10.0)
    assert w.on_read(20, "AE670S", 10.5).alert
    w.forget(20)                                        # car "left" (tracker lost it)
    w.on_read(31, "AE670S", 30.0)
    h = w.on_read(31, "AE670S", 30.5)                   # same plate, new id, 20 s later
    assert h.alert is False and w.plate_of(31) == "AE670S"   # red, but no 2nd alert/snapshot
    w.forget(31)
    w.on_read(40, "AE670S", 200.0)
    assert w.on_read(40, "AE670S", 200.5).alert         # long after: a new visit -> new alert


def test_watch_reloads_list_by_clock(tmp_path):
    w, con, folder, clock = make_watch(tmp_path, plates="AE670S\n", reload_seconds=30)
    (folder / "plates.txt").write_text("AE670S\nAV6190\n", encoding="utf-8")
    vs.sync(con, folder, lambda: None)
    clock["now"] = 10
    w.maybe_reload()
    assert w.on_read(1, "AV6190", 1.0) is None          # not reloaded yet
    clock["now"] = 31
    w.maybe_reload()
    assert w.on_read(1, "AV6190", 1.0).match.plate == "AV6190"


def test_insert_and_reset_alerts(tmp_path):
    con = vs.connect(tmp_path / "anpr.db")
    vs.insert_alert(con, {"camera_id": "anpr3", "track_id": 20, "wanted_plate": "AE670S", "read_text": "AE670S",
                          "diff": 0, "captured_at": "2026-12-02 15:30:10"})
    vs.insert_alert(con, {"camera_id": "cam1", "wanted_plate": "A3K961", "captured_at": "2026-12-02 15:31:00"})
    assert vs.delete_camera_alerts(con, "anpr3") == 1
    rows = con.execute("SELECT camera_id FROM vehicle_sheeter_alerts").fetchall()
    assert [r[0] for r in rows] == ["cam1"]


def test_similarity_and_name():
    assert vs.similarity("AE670S", 0) == 1.0
    assert vs.similarity("AE670S", 1) == 0.833
    assert vs.list_name("car2.jpg", "AE670S") == "car2"
    assert vs.list_name(None, "AE670S") == "AE670S"


def test_tracking_view_until_and_duration(tmp_path):
    from datetime import datetime
    w, con, *_ = make_watch(tmp_path)
    w.on_read(20, "AE670S", 10.0)
    assert w.on_read(20, "AE670S", 10.5).alert
    stamp = datetime(2026, 12, 2, 15, 30, 10)
    row_id = vs.insert_alert(con, {"camera_id": "anpr3", "track_id": 20, "wanted_plate": "AE670S",
                                   "read_text": "AE670S", "diff": 0, "ocr_conf": 0.987,
                                   "list_photo": "data/history_sheeters_vehicles/car2.jpg", "name": "car2",
                                   "similarity": 1.0, "captured_at": f"{stamp:%Y-%m-%d %H:%M:%S}",
                                   "scene_photo": "storage/anpr/sheeter_alerts/anpr3/x.jpg"})
    w.opened("AE670S", row_id, 10.5, stamp)
    r = vs.tracking_rows(con)[0]
    assert r["until"] is None                           # still in view

    w.leave(20, 18.0)                                   # last seen 7.5 s after the alert
    r = vs.tracking_rows(con, plate="ae-670s")[0]
    assert dict(r) == {"name": "car2", "camera": "anpr3", "timestamp": "2026-12-02 15:30:10",
                       "until": "2026-12-02 15:30:17", "duration_sec": 7.5, "similarity": 1.0, "quality": 0.987,
                       "snapshot": "storage/anpr/sheeter_alerts/anpr3/x.jpg",
                       "list_photo": "data/history_sheeters_vehicles/car2.jpg", "plate": "AE670S", "track_id": 20}
    assert vs.tracking_rows(con, camera="cam1") == []


def test_same_visit_new_id_extends_same_row(tmp_path):
    from datetime import datetime
    w, con, *_ = make_watch(tmp_path)
    w.on_read(20, "AE670S", 10.0)
    w.on_read(20, "AE670S", 10.5)
    row_id = vs.insert_alert(con, {"camera_id": "anpr3", "wanted_plate": "AE670S", "captured_at": "2026-12-02 15:30:10"})
    w.opened("AE670S", row_id, 10.5, datetime(2026, 12, 2, 15, 30, 10))
    w.leave(20, 12.0)
    w.on_read(31, "AE670S", 13.0)
    w.on_read(31, "AE670S", 13.5)                       # same visit, new id: no 2nd alert
    w.leave(31, 25.5)
    rows = vs.tracking_rows(con)
    assert len(rows) == 1 and rows[0]["duration_sec"] == 15.0


def test_old_alert_table_gets_new_columns(tmp_path):
    import sqlite3
    path = tmp_path / "anpr.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE vehicle_sheeter_alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, camera_id TEXT NOT NULL, "
                "camera_name TEXT, track_id INTEGER, vehicle_type TEXT, wanted_plate TEXT NOT NULL, read_text TEXT, "
                "diff INTEGER, ocr_conf REAL, list_photo TEXT, captured_at TEXT NOT NULL, video_time TEXT, "
                "scene_photo TEXT)")
    con.execute("INSERT INTO vehicle_sheeter_alerts (camera_id, wanted_plate, captured_at) VALUES ('anpr3', 'AE670S', 'x')")
    con.commit()
    con.close()
    con = vs.connect(path)
    assert [r["plate"] for r in vs.tracking_rows(con)] == ["AE670S"]   # old row kept, view works


def test_typed_rows_replaced_each_sync(tmp_path):
    folder = tmp_path / "list"
    folder.mkdir()
    con = vs.connect(tmp_path / "anpr.db")
    (folder / "plates.txt").write_text("MH12AB1234\n", encoding="utf-8")
    vs.sync(con, folder, lambda: None)
    (folder / "plates.txt").write_text("KA02MN1828\n", encoding="utf-8")
    vs.sync(con, folder, lambda: None)
    assert vs.wanted_plates(con) == ["KA02MN1828"]
