from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from hybrid_rag.download import documents, load_questions, pdf_url


def _row(i: int, doc: str, company: str, sector: str, pages: list[int]) -> dict:
    return {
        "financebench_id": f"fb_{i}",
        "company": company,
        "doc_name": doc,
        "question_type": "metrics-generated",
        "question_reasoning": "",
        "domain_question_num": None,
        "question": f"question {i}?",
        "answer": f"answer {i}",
        "justification": "because",
        "dataset_subset_label": "OPEN_SOURCE",
        "evidence": [
            {
                "evidence_text": "snippet",
                "doc_name": doc,
                "evidence_page_num": p,
                "evidence_text_full_page": f"full page {p}",
            }
            for p in pages
        ],
        "gics_sector": sector,
        "doc_type": "10k",
        "doc_period": 2018,
        "doc_link": "https://example.com",
    }


def _parquet(tmp_path: Path) -> Path:
    rows = [
        _row(1, "ACME_2018_10K", "Acme", "Industrials", [3]),
        _row(2, "ACME_2018_10K", "Acme", "Industrials", [5, 6]),
        _row(3, "BANK_2018_10K", "Bank", "Financials", [0]),
    ]
    path = tmp_path / "fb.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_load_questions_maps_fields(tmp_path: Path) -> None:
    qs = load_questions(_parquet(tmp_path))
    assert [q.id for q in qs] == ["fb_1", "fb_2", "fb_3"]
    q = qs[1]
    assert q.sector == "Industrials"
    assert q.doc_period == 2018
    assert [(e.doc_name, e.page, e.text) for e in q.evidence] == [
        ("ACME_2018_10K", 5, "full page 5"),
        ("ACME_2018_10K", 6, "full page 6"),
    ]


def test_documents_are_unique_with_sector(tmp_path: Path) -> None:
    docs = documents(load_questions(_parquet(tmp_path)))
    assert [(d.doc_name, d.company, d.sector) for d in docs] == [
        ("ACME_2018_10K", "Acme", "Industrials"),
        ("BANK_2018_10K", "Bank", "Financials"),
    ]


def test_pdf_url_for_doc() -> None:
    assert pdf_url("3M_2018_10K") == (
        "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/3M_2018_10K.pdf"
    )


def test_unsafe_doc_name_is_rejected(tmp_path: Path) -> None:
    import pydantic
    import pytest

    rows = [_row(1, "../../evil", "Evil", "Industrials", [0])]
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(pydantic.ValidationError):
        load_questions(path)
