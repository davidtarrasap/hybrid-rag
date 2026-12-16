import numpy as np
import psycopg
import pytest

from hybrid_rag.models import FakeEmbedder, FakeReranker
from hybrid_rag.retrieve import search
from tests.fixtures_corpus import load_corpus

pytestmark = pytest.mark.db

EMB, RER = FakeEmbedder(), FakeReranker()


@pytest.fixture
def corpus(conn: psycopg.Connection) -> psycopg.Connection:
    load_corpus(conn)
    return conn


def test_bm25_finds_exact_term(corpus: psycopg.Connection) -> None:
    hits = search(corpus, "admin", "capital expenditure", "bm25", EMB, None)
    assert hits[0].page == 50 and hits[0].doc_name == "BANK_2022_10K"
    assert "bm25" in hits[0].scores


def test_dense_ranks_by_vector_similarity(corpus: psycopg.Connection) -> None:
    query = "oncology clinical trials"
    hits = search(corpus, "admin", query, "dense", EMB, None)
    q = EMB.embed_query(query)
    sims = [float(q @ EMB.embed_documents([f"{h.header}\n{h.text}"])[0]) for h in hits]
    assert sims == sorted(sims, reverse=True)
    assert hits[0].doc_name == "PHARMA_2022_10K"


def test_hybrid_contains_both_tops(corpus: psycopg.Connection) -> None:
    query = "capital expenditure oncology"
    bm25 = search(corpus, "admin", query, "bm25", EMB, None)[0]
    dense = search(corpus, "admin", query, "dense", EMB, None)[0]
    hybrid = {h.chunk_id for h in search(corpus, "admin", query, "hybrid", EMB, None)}
    assert {bm25.chunk_id, dense.chunk_id} <= hybrid


def test_rerank_reorders_top(corpus: psycopg.Connection) -> None:
    hits = search(corpus, "admin", "net interest income", "hybrid_rerank", EMB, RER)
    scores = [h.scores["rerank"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0].doc_name == "BANK_2022_10K"


@pytest.mark.parametrize("config", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_filter_is_inside_the_query_not_after(corpus: psycopg.Connection, config: str) -> None:
    # 60 Industrials chunks outrank the 10 Financials ones; a post-filter would starve.
    hits = search(corpus, "analyst_financials", "revenue", config, EMB, RER, k=8)  # type: ignore[arg-type]
    assert len(hits) == 8
    assert {h.sector for h in hits} == {"Financials"}


def test_rls_blocks_even_without_filter(corpus: psycopg.Connection) -> None:
    hits = search(
        corpus, "analyst_financials", "revenue", "hybrid", EMB, None, k=8, _sector_filter=False
    )
    assert hits and {h.sector for h in hits} == {"Financials"}


def test_user_with_no_sectors_gets_nothing(corpus: psycopg.Connection) -> None:
    for config in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        assert search(corpus, "admin", "revenue", config, EMB, RER, sectors=frozenset()) == []  # type: ignore[arg-type]


def test_query_syntax_is_inert(corpus: psycopg.Connection) -> None:
    nasty = 'revenue" OR sector:Utilities (- AND NOT \\ * ~2 ^3 /'
    hits = search(corpus, "analyst_financials", nasty, "bm25", EMB, None)
    assert {h.sector for h in hits} <= {"Financials"}


def test_scores_are_finite(corpus: psycopg.Connection) -> None:
    hits = search(corpus, "admin", "revenue", "hybrid", EMB, None)
    assert all(np.isfinite(v) for h in hits for v in h.scores.values())


def test_bm25_matches_inflected_words_and_ignores_stopwords(corpus: psycopg.Connection) -> None:
    hits = search(corpus, "admin", "expenditures", "bm25", EMB, None)
    assert hits and hits[0].doc_name == "BANK_2022_10K"
    assert search(corpus, "admin", "the of and is", "bm25", EMB, None) == []


def test_bm25_does_not_pay_for_an_embedding(corpus: psycopg.Connection) -> None:
    class NoEmbedder(FakeEmbedder):
        def embed_query(self, text: str) -> np.ndarray:
            raise AssertionError("bm25 must not embed the question")

    assert search(corpus, "admin", "revenue", "bm25", NoEmbedder(), None)
