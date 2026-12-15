"""Validate FinanceBench evidence page numbers against the parsed PDFs.

Page numbers are checked, not assumed: an evidence item counts only if its full-page text
matches the parsed text of that page, or of a page within a small window around it.
"""

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from hybrid_rag.download import Evidence

MIN_SCORE = 80.0


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def match_evidence(pages: dict[int, str], ev: Evidence, window: int = 2) -> int | None:
    """The page that holds `ev`'s text, preferring the given page, or None if none matches."""
    target = _norm(ev.text)
    best: tuple[float, int, int] | None = None  # (score, -distance, page)
    for page in range(ev.page - window, ev.page + window + 1):
        if page not in pages:
            continue
        score = fuzz.ratio(target, _norm(pages[page]))
        cand = (score, -abs(page - ev.page), page)
        if score >= MIN_SCORE and (best is None or cand > best):
            best = cand
    return None if best is None else best[2]


@dataclass
class PageReport:
    matched: int = 0
    shifted: dict[tuple[str, int], int] = field(default_factory=dict)
    unmatched: list[tuple[str, int]] = field(default_factory=list)

    def resolve(self, doc_name: str, page: int) -> int | None:
        """The validated page for a FinanceBench (doc, page), or None if it is unusable."""
        if (doc_name, page) in self.unmatched:
            return None
        return self.shifted.get((doc_name, page), page)


def validate_all(pages_by_doc: dict[str, dict[int, str]], evidence: list[Evidence]) -> PageReport:
    report = PageReport()
    for ev in evidence:
        key = (ev.doc_name, ev.page)
        if key in report.shifted or key in report.unmatched:
            continue
        found = match_evidence(pages_by_doc.get(ev.doc_name, {}), ev)
        if found is None:
            report.unmatched.append(key)
        elif found == ev.page:
            report.matched += 1
        else:
            report.shifted[key] = found
    return report
