import psycopg
import pytest

from hybrid_rag.chunking import Chunk
from hybrid_rag.download import Document
from hybrid_rag.ingest import compute_umap, load_chunks
from hybrid_rag.models import FakeEmbedder

pytestmark = pytest.mark.db

DOCS = [
    Document(
        doc_name="ACME_2018_10K",
        company="Acme",
        doc_type="10k",
        doc_period=2018,
        sector="Industrials",
    ),
    Document(
        doc_name="BANK_2018_10K",
        company="Bank",
        doc_type="10k",
        doc_period=2018,
        sector="Financials",
    ),
]


def _chunks(n: int = 8) -> list[Chunk]:
    return [
        Chunk(doc_name=DOCS[i % 2].doc_name, page=i, kind="text", header="h", text=f"text {i} w{i}")
        for i in range(n)
    ]


def test_load_is_idempotent(conn: psycopg.Connection) -> None:
    emb = FakeEmbedder()
    assert load_chunks(conn, DOCS, _chunks(), emb) == 8
    assert load_chunks(conn, DOCS, _chunks(), emb) == 8
    assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (8,)


def test_chunks_inherit_document_sector(conn: psycopg.Connection) -> None:
    load_chunks(conn, DOCS, _chunks(), FakeEmbedder())
    rows = conn.execute("SELECT DISTINCT doc_name, sector FROM chunks ORDER BY 1").fetchall()
    assert rows == [("ACME_2018_10K", "Industrials"), ("BANK_2018_10K", "Financials")]


def test_umap_fills_coordinates(conn: psycopg.Connection) -> None:
    load_chunks(conn, DOCS, _chunks(30), FakeEmbedder())
    compute_umap(conn)
    assert conn.execute("SELECT count(*) FROM chunks WHERE umap_x IS NULL").fetchone() == (0,)


def test_sector_change_reaches_existing_chunks(conn: psycopg.Connection) -> None:
    from hybrid_rag.ingest import upsert_documents

    load_chunks(conn, DOCS, _chunks(), FakeEmbedder())
    moved = DOCS[0].model_copy(update={"sector": "Utilities"})
    upsert_documents(conn, [moved])
    rows = conn.execute(
        "SELECT DISTINCT sector FROM chunks WHERE doc_name = %s", (moved.doc_name,)
    ).fetchall()
    assert rows == [("Utilities",)]


def test_chunk_sector_must_match_its_document(conn: psycopg.Connection) -> None:
    load_chunks(conn, DOCS, _chunks(), FakeEmbedder())
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        conn.execute(
            "INSERT INTO chunks (doc_name, page, kind, header, text, sector) "
            "VALUES ('ACME_2018_10K', 0, 'text', 'h', 't', 'Financials')"
        )
    conn.rollback()
