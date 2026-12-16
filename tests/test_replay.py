from pathlib import Path

import psycopg
import pytest

from agent_eval.llm import ChatResponse, ScriptedLLM
from hybrid_rag.eval_retrieval import run_retrieval
from hybrid_rag.harness_adapter import RagAgent
from hybrid_rag.models import FakeEmbedder, FakeReranker
from hybrid_rag.replay import Replay
from hybrid_rag.retrieve import search
from tests.fixtures_corpus import load_corpus

pytestmark = pytest.mark.db
QUESTION = "capital expenditure 2022"


@pytest.fixture
def saved(conn: psycopg.Connection, tmp_path: Path) -> Path:
    load_corpus(conn)
    out = tmp_path / "retrieval.jsonl"
    jobs = [("q1", "admin", QUESTION)]
    run_retrieval(conn, jobs, ["hybrid_rerank"], FakeEmbedder(), FakeReranker(), out)
    return out


def test_replay_returns_what_live_search_returns(conn: psycopg.Connection, saved: Path) -> None:
    live = search(conn, "admin", QUESTION, "hybrid_rerank", FakeEmbedder(), FakeReranker())
    assert Replay(saved).hits(conn, "admin", QUESTION, "hybrid_rerank") == live


def test_replay_still_goes_through_row_level_security(
    conn: psycopg.Connection, saved: Path
) -> None:
    # A saved result relabelled for another user must not hand over chunks they cannot read.
    saved.write_text(
        saved.read_text(encoding="utf-8").replace('"user": "admin"', '"user": "analyst_tech"'),
        encoding="utf-8",
    )
    assert Replay(saved).hits(conn, "analyst_tech", QUESTION, "hybrid_rerank") == []


def test_a_question_that_was_not_saved_is_an_error(conn: psycopg.Connection, saved: Path) -> None:
    with pytest.raises(KeyError):
        Replay(saved).hits(conn, "admin", "another question", "hybrid_rerank")


def test_agent_answers_from_the_replay_without_models(
    conn: psycopg.Connection, saved: Path
) -> None:
    agent = RagAgent(
        conn,
        user="admin",
        config="hybrid_rerank",
        embedder=None,
        reranker=None,
        llm=ScriptedLLM([ChatResponse(content="Capex was $1,577 [1].")]),
        threshold=None,
        replay=Replay(saved),
    )
    trace = agent.run(QUESTION)
    assert trace.error is None
    assert trace.tool_calls[1].arguments == {"doc_name": "BANK_2022_10K", "page": 50}
