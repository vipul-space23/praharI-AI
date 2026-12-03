from src.core.geometry import distance_to_line, projection_t, side_of_line

A, B = (0.0, 100.0), (200.0, 100.0)  # horizontal line at y=100


def test_side_of_line_opposite_signs():
    assert side_of_line((100, 50), A, B) * side_of_line((100, 150), A, B) < 0


def test_point_on_line_is_zero():
    assert side_of_line((50, 100), A, B) == 0


def test_distance_to_line():
    assert distance_to_line((100, 130), A, B) == 30


def test_projection_inside_and_beyond_ends():
    assert projection_t((100, 0), A, B) == 0.5
    assert projection_t((-50, 100), A, B) < 0
    assert projection_t((300, 100), A, B) > 1


def test_zero_length_line_is_safe():
    assert distance_to_line((5, 5), A, A) == 0.0
    assert projection_t((5, 5), A, A) == 0.0
