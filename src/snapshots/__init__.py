"""Snapshots: save a picture + a JSON log line. OFF unless switched on per camera.

config/cameras.yaml, per camera:
    snapshot:
      persons: true    # people crossing lines IN / OUT  (pick lines: line snapshot: [in, out])
      vehicles: true   # vehicles entering zones         (pick what: zone snapshot: [truck, red car])

    targets.py   zone words ("red car" -> class car + colour red)
    color.py     is this car red or blue? (simple pixel colour check)
    capture.py   save picture + append to persons.jsonl / vehicles.jsonl
"""
