"""FinanceBench questions and the filings they cite. Neither is redistributed: both are
downloaded from their source (CC BY-NC 4.0, Islam et al., 2023, arXiv:2311.11944)."""

from pathlib import Path
from typing import Annotated

import httpx
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

PARQUET_URL = (
    "https://huggingface.co/datasets/PatronusAI/financebench/resolve/"
    "refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)
# Document names become file names and URL paths: allow only what FinanceBench uses.
DocName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_&.-]*$")]

PDF_BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/"


class Evidence(BaseModel):
    doc_name: DocName
    page: int  # 0-indexed over the PDF, as FinanceBench gives it (validated in pages.py)
    text: str  # the full text of that page


class Question(BaseModel):
    id: str
    company: str
    doc_name: DocName
    question_type: str
    question: str
    answer: str
    justification: str
    sector: str
    doc_type: str
    doc_period: int
    evidence: list[Evidence]


class Document(BaseModel):
    doc_name: DocName
    company: str
    doc_type: str
    doc_period: int
    sector: str


def load_questions(parquet: Path) -> list[Question]:
    rows = pq.read_table(parquet).to_pylist()
    return [
        Question(
            id=r["financebench_id"],
            company=r["company"],
            doc_name=r["doc_name"],
            question_type=r["question_type"],
            question=r["question"],
            answer=r["answer"],
            justification=r["justification"] or "",
            sector=r["gics_sector"],
            doc_type=r["doc_type"],
            doc_period=r["doc_period"],
            evidence=[
                Evidence(
                    doc_name=e["doc_name"],
                    page=e["evidence_page_num"],
                    text=e["evidence_text_full_page"],
                )
                for e in r["evidence"]
            ],
        )
        for r in rows
    ]


def documents(questions: list[Question]) -> list[Document]:
    seen: dict[str, Document] = {}
    for q in questions:
        seen.setdefault(
            q.doc_name,
            Document(
                doc_name=q.doc_name,
                company=q.company,
                doc_type=q.doc_type,
                doc_period=q.doc_period,
                sector=q.sector,
            ),
        )
    return list(seen.values())


def pdf_url(doc_name: str) -> str:
    return f"{PDF_BASE}{doc_name}.pdf"


def _fetch(client: httpx.Client, url: str, dest: Path) -> int:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for block in resp.iter_bytes():
                f.write(block)
    tmp.replace(dest)
    return dest.stat().st_size


def download_all(data: Path) -> tuple[int, int, int]:
    """Download the questions and every cited PDF into `data`. Returns (questions, pdfs, bytes)."""
    (data / "pdfs").mkdir(parents=True, exist_ok=True)
    parquet = data / "financebench.parquet"
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        total = _fetch(client, PARQUET_URL, parquet)
        questions = load_questions(parquet)
        docs = documents(questions)
        for d in docs:
            total += _fetch(client, pdf_url(d.doc_name), data / "pdfs" / f"{d.doc_name}.pdf")
    return len(questions), len(docs), total
