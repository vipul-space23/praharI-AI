"""Is this vehicle red or blue? Looks at the middle of its box.

Simple on purpose: count pixels whose colour (HSV) is clearly red or clearly blue.
If at least ``min_share`` of the middle area is one of them, that is the colour.
Grey / white / black / dark pixels are ignored (low saturation or brightness),
so shadows and windows do not count. Can be wrong at night or in strong shadow.
"""

import cv2
import numpy as np

MIN_SHARE = 0.25  # this much of the middle area must be the colour
MIN_SAT = 90  # 0..255: below this a pixel is greyish, not a colour
MIN_VAL = 50  # 0..255: below this a pixel is too dark to judge


def vehicle_color(image: np.ndarray, box: tuple[int, int, int, int],
                  min_share: float = MIN_SHARE) -> str | None:
    """'red', 'blue' or None (other colour / cannot tell)."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    # middle half of the box: mostly body, little road around it
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = max(0, x1 + bw // 4), max(0, y1 + bh // 4)
    cx2, cy2 = min(w, x2 - bw // 4), min(h, y2 - bh // 4)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    hsv = cv2.cvtColor(image[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    colourful = (sat >= MIN_SAT) & (val >= MIN_VAL)
    # OpenCV hue is 0..179: red wraps around 0, blue is about 100..130
    red = colourful & ((hue <= 10) | (hue >= 170))
    blue = colourful & (hue >= 100) & (hue <= 130)
    total = hue.size
    shares = {"red": red.sum() / total, "blue": blue.sum() / total}
    best = max(shares, key=shares.get)
    return best if shares[best] >= min_share else None
