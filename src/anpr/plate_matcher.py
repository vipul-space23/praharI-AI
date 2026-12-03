"""Match an OCR plate read against the wanted list (Vehicle History Sheeters). Fast, all in memory.

Rules:
    1. clean the read (capitals, only A-Z 0-9)        'ae-67o s' -> 'AE67OS'
    2. exact match                                      'AE670S' == 'AE670S'          -> diff 0
    3. near match: 1 character wrong / missing / extra  'AE67OS' vs 'AE670S'           -> diff 1
       only for reads of at least `near_min_length` chars (short reads + 1 mistake = too risky)
       two list plates equally near -> no match (can't tell which one)

Speed: the list is loaded ONCE. Exact = set lookup. Near = a ready-made table of every plate with one
character removed ('AE670S' -> 'E670S', 'A670S', 'AE70S', ...). A read only makes its own few
'one removed' versions and looks them up -> ~10 lookups, same speed for 5 or 100 000 plates.

Example:
    m = PlateMatcher(["AE670S", "A3K961"])
    m.match("AE67OS")  ->  Match(plate='AE670S', read='AE67OS', diff=1)
    m.match("ZZ9999")  ->  None
"""

from collections import defaultdict
from dataclasses import dataclass

from src.anpr.plate_rules import clean_text


@dataclass(frozen=True)
class Match:
    plate: str  # the wanted plate from the list
    read: str   # what the camera read (cleaned)
    diff: int   # 0 = exact, 1 = one character different


def one_removed(text: str) -> set[str]:
    """Every version of text with one character taken out. 'ABC' -> {'BC', 'AC', 'AB'}."""
    return {text[:i] + text[i + 1:] for i in range(len(text))}


def within_one_edit(a: str, b: str) -> bool:
    """True if a and b differ by at most 1 change (swap one char, or one char missing/extra)."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a                       # a = the shorter one
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]             # skip the one extra char in b


class PlateMatcher:
    def __init__(self, plates: list[str], near_min_length: int = 6):
        self.near_min_length = near_min_length
        self.plates: set[str] = {p for p in (clean_text(x) for x in plates) if p}
        self.removed: dict[str, set[str]] = defaultdict(set)  # 'AE70S' -> {'AE670S'}
        for p in self.plates:
            for key in one_removed(p):
                self.removed[key].add(p)

    def __len__(self) -> int:
        return len(self.plates)

    def match(self, read: str) -> Match | None:
        r = clean_text(read)
        if not r:
            return None
        if r in self.plates:
            return Match(r, r, 0)
        if len(r) < self.near_min_length:
            return None

        candidates: set[str] = set(self.removed.get(r, ()))       # read is missing one char
        for key in one_removed(r):
            if key in self.plates:                                 # read has one extra char
                candidates.add(key)
            candidates |= self.removed.get(key, set())             # one char different
        near = [p for p in candidates if within_one_edit(r, p)]   # table finds candidates, this confirms
        if len(near) == 1:
            return Match(near[0], r, 1)
        return None  # nothing near, or 2+ plates equally near (unsure -> no alert)
