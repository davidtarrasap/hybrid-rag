"""Retrieval evaluation at page level, with a hard leak gate.

A hit is a retrieved chunk on a validated evidence page. recall@k is the share of a question's
evidence pages found in the top k, averaged over questions; MRR uses the first hit in the top 10.
Leaks are checked against each chunk's true sector, read outside row-level security."""

import json
from collections import defaultdict
from pathlib import Path

import psycopg
from pydantic import BaseModel

from hybrid_rag.models import Embedder, Reranker
from hybrid_rag.pages import PageReport
from hybrid_rag.retrieve import Config, search
from hybrid_rag.users import USERS

K_MAX = 10


class RetrievedChunk(BaseModel):
    chunk_id: int
    doc_name: str
    page: int
    sector: str
    scores: dict[str, float]


class Result(BaseModel):
    qid: str
    user: str
    config: str
    question: str = ""
    hits: list[RetrievedChunk]
    seconds: float = 0.0


class Leak(BaseModel):
    qid: str
    user: str
    config: str
    chunk_id: int
    sector: str


def _pages(evidence: set[tuple[str, int]], report: PageReport) -> set[tuple[str, int]]:
    pages = set()
    for doc, page in evidence:
        resolved = report.resolve(doc, page)
        if resolved is not None:
            pages.add((doc, resolved))
    return pages


def metrics(
    results: list[Result], evidence: dict[str, set[tuple[str, int]]], report: PageReport
) -> dict[str, dict[str, float]]:
    per_config: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for r in results:
        pages = _pages(evidence.get(r.qid, set()), report)
        if not pages:
            continue  # unanswerable, permission, or no validated evidence
        ranked = [(h.doc_name, h.page) for h in r.hits[:K_MAX]]
        r5 = len(pages & set(ranked[:5])) / len(pages)
        r10 = len(pages & set(ranked[:10])) / len(pages)
        rr = next((1 / i for i, p in enumerate(ranked, 1) if p in pages), 0.0)
        per_config[r.config].append((r5, r10, rr))
    return {
        config: {
            "questions": len(rows),
            "recall@5": sum(x[0] for x in rows) / len(rows),
            "recall@10": sum(x[1] for x in rows) / len(rows),
            "mrr": sum(x[2] for x in rows) / len(rows),
        }
        for config, rows in per_config.items()
    }


def leaks(results: list[Result], true_sector: dict[int, str]) -> list[Leak]:
    found = []
    for r in results:
        for h in r.hits:
            sector = true_sector[h.chunk_id]
            if sector not in USERS[r.user]:
                found.append(
                    Leak(
                        qid=r.qid, user=r.user, config=r.config, chunk_id=h.chunk_id, sector=sector
                    )
                )
    return found


def true_sectors(conn: psycopg.Connection, chunk_ids: set[int]) -> dict[int, str]:
    """Read as the table owner (outside RLS): the ground truth for the leak gate."""
    rows = conn.execute(
        "SELECT id, sector FROM chunks WHERE id = ANY(%s)", (sorted(chunk_ids),)
    ).fetchall()
    return dict(rows)


def run_retrieval(
    conn: psycopg.Connection,
    jobs: list[tuple[str, str, str]],
    configs: list[Config],
    embedder: Embedder,
    reranker: Reranker | None,
    out: Path,
) -> list[Result]:
    """Run (qid, user, question) x configs, appending to `out` (JSONL); already-done pairs are
    read back instead of re-run, so an interrupted run resumes where it stopped."""
    import time

    done: dict[tuple[str, str, str], Result] = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = Result.model_validate_json(line)
            done[(r.qid, r.user, r.config)] = r
    results = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for qid, user, question in jobs:
            for config in configs:
                key = (qid, user, config)
                if key not in done:
                    t = time.perf_counter()
                    hits = search(conn, user, question, config, embedder, reranker, k=K_MAX)
                    done[key] = Result(
                        qid=qid,
                        user=user,
                        config=config,
                        question=question,
                        seconds=time.perf_counter() - t,
                        hits=[
                            RetrievedChunk(
                                chunk_id=h.chunk_id,
                                doc_name=h.doc_name,
                                page=h.page,
                                sector=h.sector,
                                scores=h.scores,
                            )
                            for h in hits
                        ],
                    )
                    f.write(json.dumps(done[key].model_dump()) + "\n")
                    f.flush()
                results.append(done[key])
    return results
