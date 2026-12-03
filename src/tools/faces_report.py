"""Who came on a day? Lists every appearance (sighting) from storage/faces/faces.db.

    python -m src.tools.faces_report                       # today
    python -m src.tools.faces_report --date 2026-11-28     # one day (your local time)
    python -m src.tools.faces_report --date 2026-11-28 --camera cam1
    python -m src.tools.faces_report --person 3            # every visit of person 3
    python -m src.tools.faces_report --journey             # each person: cam1 -> cam2 -> cam3

Journey example (same person on 3 floors):
    person 1   3 cameras: cam1 -> cam2 -> cam3
        17:05:12 - 17:05:40   cam1   NEW              28.0 s
        17:05:42 - 17:06:10   cam2   FOUND  sim 0.98  28.0 s   (+30 s after cam1)
        17:06:12 - 17:06:40   cam3   FOUND  sim 0.97  28.0 s   (+30 s after cam2)

Example output:
    10:15:32  cam1      person 3   DETECTED   sim 0.72   4.2 s   (first seen 2026-11-27)
    10:16:01  cam1      person 8   NEW                   2.0 s
    10:17:44  cam1      maybe 3?   UNSURE     sim 0.43   1.4 s
    -- 2026-11-28: 3 appearances, 2 different people (1 new, 1 returning), 1 unsure
"""

import argparse
import sys
from datetime import date, datetime

from src.faces.db import FaceDB, local_day_range
from src.paths import FACES_DIR

WORD = {"detected": "DETECTED", "not_found": "NEW", "unsure": "UNSURE"}


def local(ts: str | None) -> datetime | None:
    return datetime.fromisoformat(ts).astimezone() if ts else None


def print_rows(rows: list[dict]) -> None:
    for r in rows:
        start = local(r["start_time"])
        who = f"maybe {r['face_id']}?" if r["status"] == "unsure" else f"person {r['face_id']}"
        if r["label"]:
            who += f" ({r['label']})"
        sim = f"sim {r['similarity']:.2f}" if r["similarity"] is not None else ""
        dur = f"{r['duration_sec']:.1f} s" if r["duration_sec"] is not None else ""
        first = local(r["first_seen"])
        returning = (r["status"] == "detected" and first and start
                     and first.date() < start.date())
        print(f"{start:%Y-%m-%d %H:%M:%S}  {r['camera'] or '-':<10} {who:<12} "
              f"{WORD[r['status']]:<9} {sim:<9} {dur:>7}"
              f"{f'   (first seen {first:%Y-%m-%d})' if returning else ''}")


def print_journeys(rows: list[dict]) -> None:
    """Group appearances by person: where did each one go, in time order.
    UNSURE rows are left out (not sure it was them)."""
    by_person: dict[int, list[dict]] = {}
    for r in rows:
        if r["status"] != "unsure":
            by_person.setdefault(r["face_id"], []).append(r)
    for pid, visits in sorted(by_person.items()):
        cams = [v["camera"] or "-" for v in visits]
        name = f"person {pid}" + (f" ({visits[0]['label']})" if visits[0]["label"] else "")
        print(f"{name:<12} {len(set(cams))} camera(s): {' -> '.join(cams)}")
        prev = None
        for v in visits:
            start, end = local(v["start_time"]), local(v["end_time"])
            sim = f"sim {v['similarity']:.2f}" if v["similarity"] is not None else ""
            dur = f"{v['duration_sec']:.1f} s" if v["duration_sec"] is not None else ""
            gap = ""
            if prev is not None and start:
                gap = f"   (+{(start - prev[1]).total_seconds():.0f} s after {prev[0]})"
            print(f"    {start:%H:%M:%S} - {end:%H:%M:%S}   {v['camera'] or '-':<8} "
                  f"{WORD[v['status']].replace('DETECTED', 'FOUND'):<6} {sim:<9} {dur:>7}{gap}")
            prev = (v["camera"], start)
        print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--date", type=date.fromisoformat, default=None,
                    help="day to show, YYYY-MM-DD, local time (default: today)")
    ap.add_argument("--camera", default=None, help="only this camera / video file")
    ap.add_argument("--person", type=int, default=None, help="every visit of this person id")
    ap.add_argument("--journey", action="store_true",
                    help="group by person: which cameras, in time order (with --date: that day)")
    args = ap.parse_args(argv)

    path = FACES_DIR / "faces.db"
    if not path.exists():
        print(f"no database yet: {path}")
        return 1
    db = FaceDB(path)
    try:
        if args.person is not None:
            rows = [r for r in db.sightings_between("0000", "9999", args.camera)
                    if r["face_id"] == args.person]
            print_rows(rows)
            print(f"-- person {args.person}: {len(rows)} appearances")
            return 0
        day = args.date or date.today()
        rows = db.sightings_between(*local_day_range(day), camera=args.camera)
        if args.journey:
            print_journeys(rows)
            return 0
        print_rows(rows)
        sure = [r for r in rows if r["status"] != "unsure"]
        people = {r["face_id"] for r in sure}
        new = {r["face_id"] for r in sure if r["status"] == "not_found"}
        print(f"-- {day}: {len(rows)} appearances, {len(people)} different people "
              f"({len(new)} new, {len(people - new)} returning), "
              f"{len(rows) - len(sure)} unsure")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
