"""Faces: find faces in video, recognise people seen before (ArcFace), log new / known.

    engine.py    find faces + turn each into 512 numbers (only file that imports insightface)
    db.py        SQLite: faces (one row per person) + sightings (one row per log event)
    matcher.py   recognition: compare the vector with the db -> "detected" or "not_found"
    quality.py   score 0..1 per face photo: size, sharp, front-facing, bright, model-sure
    tracker.py   follow each face across frames, so one person = one decision, not 300
    logger.py    save face picture + db row + JSON line

Run:  python -m src.tools.run_faces data/faces/face.mp4
"""
