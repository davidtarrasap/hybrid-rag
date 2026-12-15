"""Load chunks with their embeddings into Postgres, and compute the 2D corpus map."""

import numpy as np
import psycopg

from hybrid_rag.chunking import Chunk
from hybrid_rag.download import Document
from hybrid_rag.models import Embedder


def upsert_documents(conn: psycopg.Connection, docs: list[Document]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO documents (doc_name, company, doc_type, doc_period, sector) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (doc_name) DO UPDATE SET "
            "company = EXCLUDED.company, doc_type = EXCLUDED.doc_type, "
            "doc_period = EXCLUDED.doc_period, sector = EXCLUDED.sector",
            [(d.doc_name, d.company, d.doc_type, d.doc_period, d.sector) for d in docs],
        )
    conn.commit()


def load_chunks(
    conn: psycopg.Connection,
    docs: list[Document],
    chunks: list[Chunk],
    embedder: Embedder,
    batch: int = 64,
) -> int:
    """Replace the chunks of every document in `chunks`. Chunks inherit the document's sector."""
    upsert_documents(conn, docs)
    sector = {d.doc_name: d.sector for d in docs}
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_name, []).append(c)
    for doc_name, doc_chunks in by_doc.items():
        vectors: list[np.ndarray] = []
        for i in range(0, len(doc_chunks), batch):
            part = doc_chunks[i : i + batch]
            vectors.extend(embedder.embed_documents([f"{c.header}\n{c.text}" for c in part]))
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE doc_name = %s", (doc_name,))
            cur.executemany(
                "INSERT INTO chunks (doc_name, page, kind, header, text, sector, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (c.doc_name, c.page, c.kind, c.header, c.text, sector[doc_name], v)
                    for c, v in zip(doc_chunks, vectors, strict=True)
                ],
            )
    return len(chunks)


def compute_umap(conn: psycopg.Connection, seed: int = 13) -> None:
    from umap.umap_ import UMAP

    rows = conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
    ids = [r[0] for r in rows]
    matrix = np.stack([np.asarray(_vec(r[1]), dtype=np.float32) for r in rows])
    coords = UMAP(
        n_components=2, metric="cosine", random_state=seed, n_neighbors=min(15, len(ids) - 1)
    ).fit_transform(matrix)
    coords = np.asarray(coords)
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "UPDATE chunks SET umap_x = %s, umap_y = %s WHERE id = %s",
            [(float(x), float(y), i) for i, (x, y) in zip(ids, coords, strict=True)],
        )
    conn.commit()  # the SELECT above opened a transaction; the block only made a savepoint


def _vec(value: object) -> np.ndarray:
    """pgvector returns `Vector` objects in recent versions and arrays in older ones."""
    to_numpy = getattr(value, "to_numpy", None)
    return to_numpy() if to_numpy else np.asarray(value)
