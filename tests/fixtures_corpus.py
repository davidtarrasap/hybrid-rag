"""A small synthetic corpus in three sectors, loaded with the fake embedder."""

import psycopg

from hybrid_rag.chunking import Chunk
from hybrid_rag.download import Document
from hybrid_rag.ingest import load_chunks
from hybrid_rag.models import FakeEmbedder

DOCS = [
    Document(
        doc_name="BANK_2022_10K",
        company="Bank",
        doc_type="10k",
        doc_period=2022,
        sector="Financials",
    ),
    Document(
        doc_name="ACME_2022_10K",
        company="Acme",
        doc_type="10k",
        doc_period=2022,
        sector="Industrials",
    ),
    Document(
        doc_name="PHARMA_2022_10K",
        company="Pharma",
        doc_type="10k",
        doc_period=2022,
        sector="Health Care",
    ),
]


def load_corpus(conn: psycopg.Connection) -> None:
    chunks: list[Chunk] = []
    # 60 Industrials chunks that all mention revenue: more than one branch's LIMIT 50.
    for i in range(60):
        chunks.append(
            Chunk(
                doc_name="ACME_2022_10K",
                page=i,
                kind="text",
                header="Acme",
                text=f"revenue revenue segment {i} machinery orders",
            )
        )
    for i in range(10):
        chunks.append(
            Chunk(
                doc_name="BANK_2022_10K",
                page=i,
                kind="text",
                header="Bank",
                text=f"revenue from net interest income branch {i}",
            )
        )
    chunks.append(
        Chunk(
            doc_name="BANK_2022_10K",
            page=50,
            kind="table",
            header="Bank",
            text="| item | 2022 |\n|---|---|\n| capital expenditure | 1,577 |",
        )
    )
    chunks.append(
        Chunk(
            doc_name="PHARMA_2022_10K",
            page=3,
            kind="text",
            header="Pharma",
            text="drug pipeline clinical trials oncology",
        )
    )
    load_chunks(conn, DOCS, chunks, FakeEmbedder())
