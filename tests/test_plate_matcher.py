from src.anpr.plate_matcher import Match, PlateMatcher, one_removed, within_one_edit

LIST = ["AE670S", "A3K961", "AV6190", "MH12AB1234"]


def test_one_removed():
    assert one_removed("ABC") == {"BC", "AC", "AB"}


def test_within_one_edit():
    assert within_one_edit("AE670S", "AE670S")
    assert within_one_edit("AE67OS", "AE670S")      # one swapped
    assert within_one_edit("AE70S", "AE670S")       # one missing
    assert within_one_edit("AE6700S", "AE670S")     # one extra
    assert not within_one_edit("AE612S", "AE670S")  # two swapped
    assert not within_one_edit("AE6S", "AE670S")    # two missing
    assert not within_one_edit("E670SA", "AE670S")  # shifted = 2 changes


def test_exact_match_after_cleaning():
    m = PlateMatcher(LIST)
    assert m.match("ae-670 s") == Match("AE670S", "AE670S", 0)
    assert m.match("MH 12 AB 1234") == Match("MH12AB1234", "MH12AB1234", 0)


def test_near_match_one_char():
    m = PlateMatcher(LIST)
    assert m.match("AE67OS") == Match("AE670S", "AE67OS", 1)          # 0 read as O
    assert m.match("AE70S") is None                                   # 5 chars: too short for near
    assert m.match("MH12AB124") == Match("MH12AB1234", "MH12AB124", 1)  # one missing
    assert m.match("MH12AB12344") == Match("MH12AB1234", "MH12AB12344", 1)  # one extra


def test_no_match():
    m = PlateMatcher(LIST)
    assert m.match("AE612S") is None      # 2 different
    assert m.match("ZZ9999") is None
    assert m.match("") is None
    assert m.match("---") is None


def test_two_plates_equally_near_is_no_match():
    m = PlateMatcher(["AB1234", "AB1235"])
    assert m.match("AB1236") is None      # 1 away from both -> unsure
    assert m.match("AB1234").diff == 0    # exact still wins


def test_empty_list():
    m = PlateMatcher(["", "  "])
    assert len(m) == 0
    assert m.match("AE670S") is None
