"""Print the ANPR table in the terminal.

Commands (from D:\\project):
    python -m src.anpr.show_db                    # all rows
    python -m src.anpr.show_db --status ok        # only good plates
    python -m src.anpr.show_db --camera cam1      # one camera
    python -m src.anpr.show_db --check no_plate   # vehicles that got the NO NUMBER PLATE warning
    python -m src.anpr.show_db --photos           # also show the 3 photo paths per row
"""

import argparse

from src.anpr.db import DB_FILE, connect


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", help="ok / partial / unreadable / not_found")
    ap.add_argument("--check", choices=["has_plate", "no_plate", "not_checked"],
                    help="no_plate = vehicles that got the NO NUMBER PLATE warning")
    ap.add_argument("--camera", help="camera id, e.g. cam1")
    ap.add_argument("--photos", action="store_true")
    args = ap.parse_args()

    if not DB_FILE.exists():
        raise SystemExit(f"No database yet: {DB_FILE}  (run: python -m src.anpr.run_anpr)")
    con = connect()
    where, params = [], []
    if args.status:
        where.append("status = ?")
        params.append(args.status)
    if args.check:
        where.append("plate_check = ?")
        params.append(args.check)
    if args.camera:
        where.append("camera_id = ?")
        params.append(args.camera)
    sql = "SELECT * FROM plate_reads" + (" WHERE " + " AND ".join(where) if where else "")
    rows = con.execute(sql + " ORDER BY captured_at, id", params).fetchall()

    print(f"{'id':>3}  {'camera':<7} {'captured_at':<19}  {'video_time':<10}  {'type':<10} "
          f"{'plate':<11} {'status':<10} {'check':<11} {'conf':>4}  raw")
    print("-" * 112)
    for r in rows:
        conf = f"{r['ocr_conf']:.2f}" if r["ocr_conf"] else "  - "
        print(f"{r['id']:>3}  {r['camera_id']:<7} {r['captured_at']:<19}  {r['video_time'] or '-':<10}  "
              f"{r['vehicle_type']:<10} {r['plate_text'] or '-':<11} {r['status']:<10} {r['plate_check'] or '-':<11} {conf:>4}  {r['raw_text'] or ''}")
        if args.photos:
            for k in ("vehicle_photo", "plate_photo", "scene_photo"):
                if r[k]:
                    print(f"       {k:<14} {r[k]}")
    print("-" * 112)
    counts = con.execute("SELECT status, COUNT(*) FROM plate_reads GROUP BY status").fetchall()
    checks = con.execute("SELECT plate_check, COUNT(*) FROM plate_reads GROUP BY plate_check").fetchall()
    print(f"{len(rows)} rows.  " + "  ".join(f"{s}: {n}" for s, n in counts) + f"   DB: {DB_FILE}")
    print("plate check:  " + "  ".join(f"{s or '-'}: {n}" for s, n in checks))


if __name__ == "__main__":
    main()
