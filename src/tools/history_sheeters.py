"""Manage the history-sheeter list (people NOT allowed on campus) and see their alerts.

    python -m src.tools.history_sheeters sample --count 4  # TEST: 4 random captured faces -> the list
    python -m src.tools.history_sheeters sync              # photos in data/history_sheeters -> vectors
    python -m src.tools.history_sheeters list              # who is on the list
    python -m src.tools.history_sheeters alerts            # every time one was seen (all days)
    python -m src.tools.history_sheeters alerts --date 2026-11-30

Add a person   : put their photo in data/history_sheeters/  (name.jpg, or a folder name/ with
                 several photos), then run sync (run_faces also syncs by itself at start).
Remove a person: delete their photo(s), then run sync.

Test flow (same video):
    1) python -m src.tools.run_faces data/faces/face.mp4 ... --reset      # stores everyone
    2) python -m src.tools.history_sheeters sample --count 4            # 4 of them -> the list
    3) python -m src.tools.run_faces data/faces/face.mp4 ...  (NO --reset)
       -> everyone green DETECTED, the 4 have a RED CIRCLE, unknown new people still stored
"""

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

from src.faces.db import FaceDB, local_day_range
from src.faces.engine import MODELS
from src.faces.history_sheeters import HistorySheeters
from src.faces.matcher import lines_for
from src.logging_setup import setup_logging
from src.paths import FACES_DIR, HISTORY_SHEETERS_DIR, SHEETER_ALERTS_DIR, from_root


def take_samples(persons: Path, folder: Path, count: int) -> list[Path]:
    """TEST ONLY: copy ``count`` random captured person photos into the list folder as
    sample_1_person_0003.jpg ... Old sample_*.jpg are removed first (real photos are kept)."""
    import random
    import shutil

    photos = sorted(persons.glob("person_*.jpg")) if persons.exists() else []
    if not photos:
        return []
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("sample_*.jpg"):
        old.unlink()
    picked = []
    for i, p in enumerate(sorted(random.sample(photos, min(count, len(photos)))), 1):
        person = "_".join(p.stem.split("_")[:2])  # person_0003
        dst = folder / f"sample_{i}_{person}.jpg"
        shutil.copy(p, dst)  # new file time -> always embedded again by sync
        picked.append(dst)
    return picked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["sample", "sync", "list", "alerts"])
    ap.add_argument("--count", type=int, default=4,
                    help="sample: how many random captured faces to put on the list (default 4)")
    ap.add_argument("--dir", type=Path, default=HISTORY_SHEETERS_DIR, help="photos folder")
    ap.add_argument("--model", choices=MODELS, default="antelopev2",
                    help="face model (must be the same as run_faces, default antelopev2)")
    ap.add_argument("--date", type=date.fromisoformat, default=None,
                    help="alerts: only this day (YYYY-MM-DD, local time)")
    args = ap.parse_args(argv)
    setup_logging("INFO")

    db = FaceDB(FACES_DIR / "faces.db", model=args.model)
    sheeters = HistorySheeters(db, SHEETER_ALERTS_DIR, lines_for(args.model)[0])
    folder = from_root(args.dir)
    try:
        if args.command == "sample":
            picked = take_samples(FACES_DIR / "persons", folder, args.count)
            if not picked:
                print(f"no captured faces in {FACES_DIR / 'persons'}: run run_faces first")
                return 1
            for p in picked:
                print("  on the list:", p.name)
            args.command = "sync"  # and turn them into vectors right away
        if args.command == "sync":
            if not folder.exists():
                print(f"no folder {folder}: create it and put photos in it")
                return 1
            engine = None
            if sheeters.needs_sync(folder):
                from src.faces.engine import FaceEngine
                engine = FaceEngine(model=args.model)
            report = sheeters.sync(folder, engine)
            print(report)
            for p in report.added:
                print("  added  :", p)
            for p in report.removed:
                print("  removed:", p)
            for p in report.no_face:
                print("  NO FACE found (use a clearer front photo):", p)
            print(f"on the list now: {sheeters.names()}")
        elif args.command == "list":
            rows = db.conn.execute("SELECT name, photo, added_at FROM history_sheeters "
                                   "WHERE model = ? ORDER BY name, id", (args.model,)).fetchall()
            for name, photo, added in rows:
                print(f"{name:<30} {photo}   (added {added})")
            print(f"-- {len({r[0] for r in rows})} people, {len(rows)} photos "
                  f"(model {args.model})")
            if sheeters.needs_sync(folder):
                print("folder changed since last sync: run  python -m src.tools.history_sheeters sync")
        else:
            sql = ("SELECT name, camera, seen_at, duration_sec, similarity, quality, snapshot "
                   "FROM history_sheeter_alerts")
            params: tuple = ()
            if args.date:
                sql += " WHERE seen_at >= ? AND seen_at < ?"
                params = local_day_range(args.date)
            rows = db.conn.execute(sql + " ORDER BY seen_at, id", params).fetchall()
            for name, cam, seen, dur, sim, q, snap in rows:
                local = datetime.fromisoformat(seen).astimezone()
                print(f"{local:%Y-%m-%d %H:%M:%S}  {cam:<10} {name:<25} "
                      f"stayed {dur or 0:>5.1f} s  sim {sim:.2f}  q {q or 0:.2f}  {snap}")
            print(f"-- {len(rows)} alerts  (full table: SELECT * FROM history_sheeter_tracking)")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
