"""Zones = vehicle loitering. Everything about zones lives in this folder.

A zone is an area drawn on the camera (setup_camera, key Z). Zones do NOT count people.
They watch vehicles (car, motorbike, bus, truck): when one stays inside a zone longer than
the zone's ``loiter_seconds`` (config/cameras.yaml), a warning is shown ("WARNING Z1")
and logged.

    loitering.py   the logic: how long each vehicle has been inside each zone
    draw.py        drawing: zone outline, vehicle timers, warning banner, zone panel
"""
