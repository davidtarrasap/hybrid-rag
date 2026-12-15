from pathlib import Path

import pytest

from hybrid_rag.parse import page_texts, parse_pdf

PDF = Path("data/pdfs/3M_2018_10K.pdf")

pytestmark = pytest.mark.models


@pytest.fixture
def pdf() -> Path:
    if not PDF.exists():
        pytest.skip("run `hrag download` first")
    return PDF


def test_page_texts_are_zero_indexed(pdf: Path) -> None:
    pages = page_texts(pdf)
    assert "Cash Flow" in pages[59]


def test_parse_keeps_pages_and_tables(pdf: Path, tmp_path: Path) -> None:
    blocks = parse_pdf(pdf, tmp_path, max_pages=(58, 61))
    assert {b.page for b in blocks} <= {58, 59, 60}
    tables = [b for b in blocks if b.kind == "table" and b.page == 59]
    assert tables and "|" in tables[0].text and "5,363" in tables[0].text
    assert (tmp_path / "3M_2018_10K.json").exists()
    assert parse_pdf(pdf, tmp_path, max_pages=(58, 61)) == blocks  # cached
