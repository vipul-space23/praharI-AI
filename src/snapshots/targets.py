"""Zone snapshot target words -> (YOLO class, colour or None). No heavy imports here.
Zones are for vehicles only; people are saved by lines (snapshot.persons)."""

from dataclasses import dataclass

# same class numbers as src/vision/detector.py (VEHICLE_CLASSES)
CLASS_BY_NAME = {"car": 2, "motorbike": 3, "bus": 5, "truck": 7}
COLORS = ("red", "blue")


@dataclass(frozen=True)
class Target:
    cls: int
    color: str | None  # None = any colour
    label: str  # as written in the config, e.g. "red car"


def parse_target(text: str) -> Target:
    """'truck' -> Target(7, None), 'red car' -> Target(2, 'red')."""
    words = text.lower().split()
    color = None
    if len(words) == 2 and words[0] in COLORS:
        color, words = words[0], words[1:]
    if len(words) != 1 or words[0] not in CLASS_BY_NAME:
        raise ValueError(
            f"unknown snapshot target '{text}'. Use one of {list(CLASS_BY_NAME)}, "
            f"optionally with a colour in front: {list(COLORS)} (e.g. 'red car')")
    return Target(CLASS_BY_NAME[words[0]], color, " ".join(([color] if color else []) + words))
