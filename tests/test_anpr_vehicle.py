import numpy as np

import cv2

from src.anpr.vehicle_detector import Vehicle, crop_with_padding, is_big_enough, photo_score


def test_sharp_photo_scores_higher_than_blurry():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    blurry = cv2.GaussianBlur(sharp, (21, 21), 0)
    assert photo_score(sharp) > photo_score(blurry)


def test_bigger_photo_scores_higher():
    rng = np.random.default_rng(0)
    big = rng.integers(0, 255, (400, 600, 3), dtype=np.uint8)
    assert photo_score(big) > photo_score(big[:100, :150])


def test_small_vehicle_is_skipped():
    assert not is_big_enough((0, 0, 50, 40), min_width=80)
    assert is_big_enough((0, 0, 120, 40), min_width=80)


def test_crop_adds_padding():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    crop = crop_with_padding(frame, (100, 100, 300, 200), pad=0.1)  # 200x100 box, +20 / +10 each side
    assert crop.shape[:2] == (120, 240)


def test_crop_never_goes_outside_frame():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    crop = crop_with_padding(frame, (0, 0, 100, 100), pad=0.5)
    assert crop.shape[:2] == (150, 150)  # only grows right/down, left/top clipped at 0


def test_vehicle_area():
    v = Vehicle(1, "car", 0.9, (10, 10, 110, 60))
    assert v.width == 100 and v.area == 5000
