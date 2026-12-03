"""Line geometry helpers. Pure math, pixel coordinates."""

import math

Point = tuple[float, float]


def side_of_line(p: Point, a: Point, b: Point) -> float:
    """Positive on one side of line a->b, negative on the other, 0 on the line."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def distance_to_line(p: Point, a: Point, b: Point) -> float:
    """Pixel distance from p to the infinite line through a and b."""
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    if length == 0:
        return 0.0
    return abs(side_of_line(p, a, b)) / length


def projection_t(p: Point, a: Point, b: Point) -> float:
    """Where p falls along the segment: 0 at a, 1 at b. Outside 0..1 = beyond the ends."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return 0.0
    return ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length_sq

def point_in_polygon(p: Point, polygon: list[Point]) -> bool:
    """True if p is inside the polygon (ray casting). Points exactly on an edge may go either way."""
    x, y = p
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):  # edge crosses the horizontal through p
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside
