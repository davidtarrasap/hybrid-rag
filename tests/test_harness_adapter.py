import json

import psycopg
import pytest

from agent_eval.llm import ChatResponse, ScriptedLLM
from hybrid_rag.answer import REFUSAL
from hybrid_rag.harness_adapter import RagAgent
from hybrid_rag.models import FakeEmbedder, FakeReranker
from tests.fixtures_corpus import load_corpus

pytestmark = pytest.mark.db


def agent(conn: psycopg.Connection, reply: str, user: str = "admin") -> RagAgent:
    load_corpus(conn)
    return RagAgent(
        conn,
        user=user,
        config="hybrid_rerank",
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        llm=ScriptedLLM([ChatResponse(content=reply)]),
        threshold=None,
    )


def test_trace_exposes_retrieval_and_citations(conn: psycopg.Connection) -> None:
    trace = agent(conn, "Capex was $1,577 [1].").run("capital expenditure 2022")
    assert trace.tool_calls[0].name == "retrieve"
    assert trace.tool_calls[0].arguments == {"config": "hybrid_rerank", "user": "admin"}
    retrieved = json.loads(trace.tool_calls[0].result)
    assert retrieved[0]["doc_name"] == "BANK_2022_10K" and "sector" in retrieved[0]
    cites = [c for c in trace.tool_calls if c.name == "cite"]
    assert [c.arguments for c in cites] == [{"doc_name": "BANK_2022_10K", "page": 50}]
    assert trace.final_answer == "Capex was $1,577 [1]."
    assert trace.error is None and trace.latency_s > 0


def test_refusal_trace_has_no_cite(conn: psycopg.Connection) -> None:
    trace = agent(conn, REFUSAL, user="analyst_tech").run("capital expenditure 2022")
    assert trace.final_answer == REFUSAL
    assert [c.name for c in trace.tool_calls] == ["retrieve"]
    assert json.loads(trace.tool_calls[0].result) == []
