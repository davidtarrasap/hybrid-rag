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
_ASKED_UNIT = re.compile(r"\b(thousand|million|billion)s?\b", re.IGNORECASE)
_NAMES = re.compile(r"\b(?:FY|Q|H)\d+\b|\b(?:10|8)-?[KQ]\b", re.IGNORECASE)  # FY22, Q2, 10-K
MAX_PROSE_WORDS = 8  # a numeric reference is a figure with a short label at most


class Figure(BaseModel):
    value: Decimal
    tolerance: Decimal
    percent: bool
    scaled: bool = False  # the text names the unit (million, billion...)
    digits: int = 0  # significant digits as written


def figures(text: str) -> list[Figure]:
    found = []
    # Padded table cells hold long runs of spaces, on which _NUM would backtrack for minutes.
    text = re.sub(r"\s+", " ", _CITATION.sub(" ", text))
    for m in _NUM.finditer(text):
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
        # "$8.70 billion" in a reference is 8.7 padded to cents, so zeros at the end are dropped.
        decimals = len(raw.split(".")[1].rstrip("0")) if "." in raw else 0
        value = Decimal(raw) * scale
        if m.group("neg") or (m.group("open") and m.group("close")):
            value = -value
        tolerance = Decimal("0.5") * Decimal(10) ** -decimals * scale
        found.append(
            Figure(
                value=value,
                tolerance=tolerance,
                percent=percent,
                scaled=bool(scale_word),
                digits=len(raw.replace(".", "").lstrip("0")),
            )
        )
    return found


def _rescale(f: Figure, scale: Decimal) -> Figure:
    return f.model_copy(update={"value": f.value * scale, "tolerance": f.tolerance * scale})


def matches(reference: str, answer: str, question: str = "") -> bool | None:
    """True if the answer states a reference figure, allowing for the rounding of either one; None
    if the reference has no figure (the judge alone decides those). A bare reference takes the
    unit its question asks for ("in USD millions")."""
    refs = figures(reference)
    if not refs or len(_NUM.sub(" ", reference).split()) > MAX_PROSE_WORDS:
        return None  # a prose answer that happens to contain numbers
    unit = _ASKED_UNIT.search(question)
    asked = _SCALES[unit.group(1).lower()] if unit else Decimal(1)

    def same(r: Figure, a: Figure) -> bool:
        if r.percent != a.percent:
            return False
        if not r.scaled and not r.percent and asked != 1:
            r = _rescale(r, asked)
            a = a if a.scaled else _rescale(a, asked)
        # An answer may round a longer reference, but not to fewer than three digits.
        tolerance = max(r.tolerance, a.tolerance if a.digits >= 3 else Decimal(0))
        return abs(a.value - r.value) <= tolerance

    return any(same(r, a) for r in refs for a in figures(answer))


def found_in(answer: str, source: str) -> tuple[int, int]:
    """(figures of `answer` that `source` states, figures of `answer`). Filings give their units in
    a heading, so a source figure also counts as thousands, millions or billions. Signs are
    ignored: a loss is written both ways. Figures the answer calculated count as missing."""
    stated = figures(source)
    scales = [Decimal(10) ** e for e in (0, 3, 6, 9)]

    def same(a: Figure, s: Figure) -> bool:
        if a.percent != s.percent:
            return False
        options = [s] if s.percent or s.scaled else [_rescale(s, k) for k in scales]
        return any(
            abs(abs(a.value) - abs(o.value)) <= max(o.tolerance, a.tolerance) for o in options
        )

    wanted = figures(_NAMES.sub(" ", answer))
    return sum(any(same(a, s) for s in stated) for a in wanted), len(wanted)
