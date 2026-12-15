"""Deterministic check for numeric answers: does the answer state the reference figure, allowing
for units (thousand/million/billion), sign conventions and the reference's own rounding?"""

import re
from decimal import Decimal

from pydantic import BaseModel

_SCALES = {
    "thousand": Decimal(10) ** 3,
    "k": Decimal(10) ** 3,
    "million": Decimal(10) ** 6,
    "mn": Decimal(10) ** 6,
    "m": Decimal(10) ** 6,
    "billion": Decimal(10) ** 9,
    "bn": Decimal(10) ** 9,
    "b": Decimal(10) ** 9,
    "trillion": Decimal(10) ** 12,
}

_NUM = re.compile(
    "(?P<neg>[-\u2212])?"
    r"\s*(?P<open>\()?\s*\$?\s*(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<close>\))?\s*(?P<pct>%|percent\b)?"
    r"(?:\s*(?P<scale>thousand|million|billion|trillion|mn|bn|k|m|b)\b)?",
    re.IGNORECASE,
)
_CITATION = re.compile(r"\[\d+\]")
MAX_PROSE_WORDS = 8  # a numeric reference is a figure with a short label at most


class Figure(BaseModel):
    value: Decimal
    tolerance: Decimal
    percent: bool


def figures(text: str) -> list[Figure]:
    found = []
    for m in _NUM.finditer(_CITATION.sub(" ", text)):
        raw = m.group("num").replace(",", "")
        scale_word = (m.group("scale") or "").lower()
        percent = bool(m.group("pct"))
        has_dollar = "$" in m.group(0)
        if (
            not percent
            and not scale_word
            and not has_dollar
            and "." not in raw
            and 1900 <= int(raw) <= 2100
        ):
            continue  # a year, not a figure
        scale = _SCALES.get(scale_word, Decimal(1))
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        value = Decimal(raw) * scale
        if m.group("neg") or (m.group("open") and m.group("close")):
            value = -value
        tolerance = Decimal("0.5") * Decimal(10) ** -decimals * scale
        found.append(Figure(value=value, tolerance=tolerance, percent=percent))
    return found


def matches(reference: str, answer: str) -> bool | None:
    """True if the answer states a reference figure within the reference's rounding; None if
    the reference has no figure (the judge alone decides those)."""
    refs = figures(reference)
    if not refs or len(_NUM.sub(" ", reference).split()) > MAX_PROSE_WORDS:
        return None  # a prose answer that happens to contain numbers
    got = figures(answer)
    return any(
        r.percent == a.percent and abs(a.value - r.value) <= r.tolerance for r in refs for a in got
    )
