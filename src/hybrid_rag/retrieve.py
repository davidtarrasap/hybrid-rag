"""Retrieval in four configurations. The user's sectors filter both branches inside SQL, before
ranking and LIMIT, and row-level security enforces them a second time (see db.as_user)."""

import re
from typing import Literal

import numpy as np
import psycopg
from pydantic import BaseModel

from hybrid_rag.db import as_user
from hybrid_rag.models import Embedder, Reranker
from hybrid_rag.users import USERS

Config = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
CONFIGS: tuple[Config, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")

BRANCH_LIMIT = 50
RRF_K = 60

_COLUMNS = "c.id, c.doc_name, c.page, c.sector, c.kind, c.header, c.text"

# The header names the company, filing and year. Filings read alike, so it counts double
# (best of 1, 2 and 4 for BM25 on the dev split).
_BM25 = """
  SELECT id, pdb.score(id) AS score FROM chunks
  WHERE (text ||| %(q)s OR header ||| %(q)s::pdb.boost(2))
    AND (NOT %(filter)s OR sector = ANY(%(sectors)s))
  ORDER BY score DESC LIMIT %(limit)s
"""

_DENSE = """
  SELECT id, 1 - (embedding <=> %(v)s) AS score FROM chunks
  WHERE (NOT %(filter)s OR sector = ANY(%(sectors)s))
  ORDER BY embedding <=> %(v)s LIMIT %(limit)s
"""

_HYBRID = f"""
WITH b AS ({_BM25}),
     d AS ({_DENSE}),
     br AS (SELECT id, score, rank() OVER (ORDER BY score DESC) AS r FROM b),
     dr AS (SELECT id, score, rank() OVER (ORDER BY score DESC) AS r FROM d),
     f AS (
       SELECT id, sum(1.0 / ({RRF_K} + r)) AS rrf FROM (
         SELECT id, r FROM br UNION ALL SELECT id, r FROM dr
       ) u GROUP BY id
     )
SELECT {_COLUMNS}, f.rrf, br.score, dr.score
FROM f JOIN chunks c ON c.id = f.id
LEFT JOIN br ON br.id = f.id LEFT JOIN dr ON dr.id = f.id
ORDER BY f.rrf DESC, c.id LIMIT %(top)s
"""


class Hit(BaseModel):
    chunk_id: int
    doc_name: str
    page: int
    sector: str
    kind: str
    header: str
    text: str
    scores: dict[str, float]


def escape_query(text: str) -> str:
    """Plain words only: the query can never carry search operators."""
    return " ".join(re.findall(r"\w+", text))


def _hit(row: tuple, scores: dict[str, float | None]) -> Hit:
    return Hit(
        chunk_id=row[0],
        doc_name=row[1],
        page=row[2],
        sector=row[3],
        kind=row[4],
        header=row[5],
        text=row[6],
        scores={k: float(v) for k, v in scores.items() if v is not None},
    )


def search(
    conn: psycopg.Connection,
    user: str,
    query: str,
    config: Config,
    embedder: Embedder,
    reranker: Reranker | None,
    k: int = 8,
    sectors: frozenset[str] | None = None,
    _sector_filter: bool = True,
) -> list[Hit]:
    """The top `k` chunks `user` may see. `sectors` overrides the user's coverage (tests only);
    `_sector_filter=False` drops the SQL filter to prove row-level security alone holds."""
    allowed = USERS[user] if sectors is None else sectors
    if not allowed:
        return []
    q = escape_query(query)
    params = {
        "q": q,
        "filter": _sector_filter,
        "sectors": sorted(allowed),
        "limit": BRANCH_LIMIT,
        "top": BRANCH_LIMIT if config == "hybrid_rerank" else k,
    }
    if config != "bm25":
        params["v"] = np.asarray(embedder.embed_query(query), dtype=np.float32)
    with as_user(conn, user, allowed) as cur:
        # Filtered HNSW scans otherwise stop at ef_search candidates and can return too few rows.
        cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        cur.execute("SET LOCAL hnsw.ef_search = 200")
        if config == "bm25":
            if not q:
                return []
            rows = cur.execute(
                f"SELECT {_COLUMNS}, b.score FROM ({_BM25}) b JOIN chunks c ON c.id = b.id "
                "ORDER BY b.score DESC, c.id LIMIT %(top)s",
                params,
            ).fetchall()
            return [_hit(r, {"bm25": r[7]}) for r in rows]
        if config == "dense":
            rows = cur.execute(
                f"SELECT {_COLUMNS}, d.score FROM ({_DENSE}) d JOIN chunks c ON c.id = d.id "
                "ORDER BY d.score DESC, c.id LIMIT %(top)s",
                params,
            ).fetchall()
            return [_hit(r, {"dense": r[7]}) for r in rows]
        if not q:  # nothing for BM25 to match: the hybrid degrades to its dense branch
            params["q"] = "␀"
        rows = cur.execute(_HYBRID, params).fetchall()  # type: ignore[arg-type]
    hits = [_hit(r, {"rrf": r[7], "bm25": r[8], "dense": r[9]}) for r in rows]
    if config == "hybrid":
        return hits
    if reranker is None:
        raise ValueError("hybrid_rerank needs a reranker")
    scores = reranker.score(query, [f"{h.header}\n{h.text}" for h in hits])
    for h, s in zip(hits, scores, strict=True):
        h.scores["rerank"] = s
    return sorted(hits, key=lambda h: -h.scores["rerank"])[:k]
