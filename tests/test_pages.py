from hybrid_rag.download import Evidence
from hybrid_rag.pages import match_evidence, validate_all

PAGES = {
    0: "Annual report cover page Acme Corporation",
    1: "Table of contents risk factors management discussion",
    2: "Consolidated statement of cash flows net income 5,363 depreciation 1,488",
    3: "Notes to the financial statements leases and pensions",
}


def _ev(page: int, text: str) -> Evidence:
    return Evidence(doc_name="ACME_2018_10K", page=page, text=text)


def test_exact_page_matches() -> None:
    assert match_evidence(PAGES, _ev(2, PAGES[2])) == 2


def test_shifted_page_is_found_within_window() -> None:
    assert match_evidence(PAGES, _ev(1, PAGES[2])) == 2


def test_unmatched_evidence_returns_none() -> None:
    assert match_evidence(PAGES, _ev(2, "a page about something else entirely, zebra")) is None


def test_whitespace_is_normalised() -> None:
    messy = "Consolidated  statement of\ncash flows \n net income 5,363 \t depreciation 1,488"
    assert match_evidence(PAGES, _ev(2, messy)) == 2


def test_validate_all_reports_matched_shifted_unmatched() -> None:
    evs = [_ev(2, PAGES[2]), _ev(1, PAGES[2]), _ev(0, "zebra zebra zebra unrelated")]
    report = validate_all({"ACME_2018_10K": PAGES}, evs)
    assert report.matched == 1
    assert report.shifted == {("ACME_2018_10K", 1): 2}
    assert report.unmatched == [("ACME_2018_10K", 0)]
    assert report.resolve("ACME_2018_10K", 1) == 2
    assert report.resolve("ACME_2018_10K", 0) is None
    assert report.resolve("ACME_2018_10K", 2) == 2
