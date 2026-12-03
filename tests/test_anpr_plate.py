import cv2
import numpy as np

from src.anpr.plate_detector import Plate, looks_like_plate, plate_score


def test_real_car_plate_passes():
    assert looks_like_plate((0, 0, 141, 44), vehicle_width=722)


def test_two_line_bike_plate_passes():
    assert looks_like_plate((0, 0, 60, 50), vehicle_width=200)


def test_tiny_box_is_rejected():
    assert not looks_like_plate((0, 0, 30, 27), vehicle_width=187)


def test_too_thin_box_is_rejected():
    assert not looks_like_plate((0, 0, 54, 6), vehicle_width=300)


def test_box_almost_as_wide_as_vehicle_is_rejected():
    assert not looks_like_plate((0, 0, 218, 169), vehicle_width=227)


def test_plate_width():
    assert Plate(0.9, (10, 20, 130, 50)).width == 120


def test_sharp_plate_scores_higher_than_blurry():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (40, 160, 3), dtype=np.uint8)
    blurry = cv2.GaussianBlur(sharp, (15, 15), 0)
    assert plate_score(sharp, 0.8) > plate_score(blurry, 0.8)


def test_more_confident_plate_scores_higher():
    rng = np.random.default_rng(0)
    crop = rng.integers(0, 255, (40, 160, 3), dtype=np.uint8)
    assert plate_score(crop, 0.9) > plate_score(crop, 0.5)


def test_empty_plate_crop_scores_zero():
    assert plate_score(np.zeros((0, 0, 3), dtype=np.uint8), 0.9) == 0.0
