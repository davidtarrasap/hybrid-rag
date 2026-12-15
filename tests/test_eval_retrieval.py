from pathlib import Path

import psycopg
import pytest

from hybrid_rag.eval_retrieval import Result, RetrievedChunk, leaks, metrics, run_retrieval
from hybrid_rag.models import FakeEmbedder, FakeReranker
from hybrid_rag.pages import PageReport


def chunk(doc: str, page: int, sector: str = "Financials", cid: int = 0) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, doc_name=doc, page=page, sector=sector, scores={})


def test_recall_and_mrr_on_toy_ranking() -> None:
    results = [
        Result(
            qid="q1",
            user="admin",
            config="bm25",
            hits=[chunk("A", 3), chunk("B", 1)] + [chunk("Z", i) for i in range(8)],
        ),
        Result(
            qid="q2",
            user="admin",
            config="bm25",
            hits=[chunk("X", 0), chunk("B", 2)] + [chunk("Z", i) for i in range(8)],
        ),
    ]
    evidence = {"q1": {("A", 3), ("A", 4)}, "q2": {("B", 2)}}
    m = metrics(results, evidence, PageReport())
    assert m["bm25"]["recall@5"] == pytest.approx(0.75)
    assert m["bm25"]["mrr"] == pytest.approx(0.75)
    assert m["bm25"]["questions"] == 2


def test_unvalidated_evidence_is_excluded() -> None:
    report = PageReport(unmatched=[("A", 4)])
    results = [Result(qid="q1", user="admin", config="dense", hits=[chunk("A", 3)])]
    m = metrics(results, {"q1": {("A", 3), ("A", 4)}}, report)
    assert m["dense"]["recall@5"] == pytest.approx(1.0)


def test_shifted_evidence_uses_the_validated_page() -> None:
    report = PageReport(shifted={("A", 4): 5})
    results = [Result(qid="q1", user="admin", config="dense", hits=[chunk("A", 5)])]
    assert metrics(results, {"q1": {("A", 4)}}, report)["dense"]["mrr"] == pytest.approx(1.0)


def test_leak_detected_against_true_sector() -> None:
    results = [
        Result(
            qid="p1",
            user="analyst_tech",
            config="hybrid",
            hits=[chunk("BANK", 1, cid=7), chunk("SOFT", 2, cid=8)],
        )
    ]
    truth = {7: "Financials", 8: "Information Technology"}
    found = leaks(results, truth)
    assert [(lk.qid, lk.chunk_id, lk.sector) for lk in found] == [("p1", 7, "Financials")]


@pytest.mark.db
def test_run_retrieval_checkpoints(conn: psycopg.Connection, tmp_path: Path) -> None:
    from tests.fixtures_corpus import load_corpus

    load_corpus(conn)
    out = tmp_path / "runs.jsonl"
    jobs = [("q1", "admin", "revenue"), ("q2", "analyst_tech", "revenue")]
    first = run_retrieval(conn, jobs, ["bm25", "hybrid"], FakeEmbedder(), FakeReranker(), out)
    assert len(first) == 4
    again = run_retrieval(conn, jobs, ["bm25", "hybrid"], FakeEmbedder(), FakeReranker(), out)
    assert again == first
    assert len(out.read_text(encoding="utf-8").splitlines()) == 4
    assert all(r.hits == [] for r in first if r.user == "analyst_tech")
