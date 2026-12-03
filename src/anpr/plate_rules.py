"""Indian number plate rules: clean the OCR text, fix letter/digit mix-ups, check the format.

Formats:
    Standard:  AA 00 A/AA/AAA 0000   e.g. MH12AB1234, KA01M5678, DL3CAB1234 (1-digit district)
    BH series: 00 BH 0000 A/AA       e.g. 22BH1234AA

Example:
    check_plate("KA02MN 182G")   ->  ("KA02MN1826", "ok")        G at a digit place -> 6
    check_plate("XA02NH7256")    ->  ("XA02NH7256", "partial")   XA is not a state code
"""

import re

STANDARD = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
BH = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

STATE_CODES = {
    # current codes (28 states + 8 UTs)
    "AP", "AR", "AS", "BR", "CG", "GA", "GJ", "HR", "HP", "JH", "KA", "KL", "MP", "MH", "MN", "ML",
    "MZ", "NL", "OD", "PB", "RJ", "SK", "TN", "TG", "TR", "UK", "UP", "WB",
    "AN", "CH", "DD", "DL", "JK", "LA", "LD", "PY",
    # old codes still on older vehicles
    "TS",  # Telangana before 2024 (now TG)
    "OR",  # Odisha before 2012 (now OD)
    "DN",  # Dadra & Nagar Haveli before 2020 (now DD)
}

TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "T": "1", "J": "1",
            "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8"}


def clean_text(raw: str) -> str:
    """Uppercase, keep only A-Z 0-9, drop the 'IND' mark at the start.
    Example: 'ka-02 mn.1828' -> 'KA02MN1828'.  'IND KA02MN1828' -> 'KA02MN1828'."""
    t = re.sub(r"[^A-Z0-9]", "", raw.upper())
    if t.startswith("IND") and len(t) > 10:
        t = t[3:]
    return t


def is_valid(text: str) -> bool:
    if BH.match(text):
        return True
    return bool(STANDARD.match(text)) and text[:2] in STATE_CODES


def _templates(n: int) -> list[str]:
    """Letter/digit pattern for each position, for a plate of n characters. L = letter, D = digit."""
    out = []
    for district in (2, 1):          # MH12..., DL3...
        middle = n - 2 - district - 4
        if 1 <= middle <= 3:
            out.append("LL" + "D" * district + "L" * middle + "DDDD")
    if n in (9, 10):                 # 22BH1234A / 22BH1234AA
        out.append("DDLLDDDD" + "L" * (n - 8))
    return out


def _apply(text: str, template: str) -> str | None:
    chars = []
    for ch, want in zip(text, template):
        if want == "L" and ch.isdigit():
            ch = TO_LETTER.get(ch)
        elif want == "D" and ch.isalpha():
            ch = TO_DIGIT.get(ch)
        if ch is None:               # no safe fix for this character
            return None
        chars.append(ch)
    return "".join(chars)


def fix_by_position(text: str) -> str:
    """Try each template; return the first fix that gives a valid plate. Else the text unchanged."""
    if is_valid(text):
        return text
    for tpl in _templates(len(text)):
        fixed = _apply(text, tpl)
        if fixed and is_valid(fixed):
            return fixed
    return text


def check_plate(raw: str) -> tuple[str, str]:
    """raw OCR text -> (plate_text, status). status: 'ok' (valid Indian plate) / 'partial' / 'unreadable'."""
    text = clean_text(raw)
    if not text:
        return "", "unreadable"
    text = fix_by_position(text)
    return text, ("ok" if is_valid(text) else "partial")
