"""Find and mask personal identifiers in free text.

Deliberately errs toward masking. A false positive costs a slightly worse
prompt; a false negative puts someone's SSN in a log file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def aba_ok(digits: str) -> bool:
    """Routing number checksum, weights 3-7-1."""
    return len(digits) == 9 and sum(int(d) * w for d, w in zip(digits, (3, 7, 1) * 3, strict=True)) % 10 == 0


def _card(m: re.Match) -> bool:
    digits = re.sub(r"\D", "", m.group())
    return 13 <= len(digits) <= 19 and luhn_ok(digits)


def _routing(m: re.Match) -> bool:
    return aba_ok(m.group())


def _ssn(m: re.Match) -> bool:
    area, group, serial = m.group("a"), m.group("g"), m.group("s")
    # never issued: area 000, 666, 9xx, group 00, serial 0000
    return area not in ("000", "666") and area[0] != "9" and group != "00" and serial != "0000"


# Order matters: the most specific patterns claim their digits first.
RULES: list[tuple[str, re.Pattern, object]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), None),
    ("SSN", re.compile(r"(?<![\d-])(?P<a>\d{3})([- ])(?P<g>\d{2})\2(?P<s>\d{4})(?![\d-])"), _ssn),
    ("CARD", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"), _card),
    ("PHONE", re.compile(r"(?<![\w-])(?:\+?1[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])"), None),
    ("ROUTING", re.compile(r"(?<!\d)\d{9}(?!\d)"), _routing),
    # anything else long enough to be an account number, including a bare SSN
    ("ACCOUNT", re.compile(r"(?<![\d.,$])\d{8,17}(?![\d]|[.,]\d)"), None),
]


@dataclass(frozen=True)
class Redacted:
    text: str
    counts: dict[str, int]


def redact(text: str) -> Redacted:
    counts: dict[str, int] = {}
    for kind, pattern, check in RULES:

        def sub(m: re.Match, kind=kind, check=check) -> str:
            if check is not None and not check(m):
                return m.group()
            counts[kind] = counts.get(kind, 0) + 1
            return f"[{kind}]"

        text = pattern.sub(sub, text)
    return Redacted(text, counts)
