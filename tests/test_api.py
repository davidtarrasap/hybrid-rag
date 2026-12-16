import time
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from fastapi.testclient import TestClient

from agent_eval.llm import ChatResponse, ScriptedLLM
from hybrid_rag.api import create_app
from hybrid_rag.models import FakeEmbedder, FakeReranker
from tests.fixtures_corpus import load_corpus

pytestmark = pytest.mark.db


@pytest.fixture
def client(conn: psycopg.Connection, db_url: str) -> TestClient:
    load_corpus(conn)
    from hybrid_rag.ingest import compute_umap

    compute_umap(conn)
    llm = ScriptedLLM([ChatResponse(content="Capex was $1,577 [1].")])
    return TestClient(create_app(db_url, FakeEmbedder(), FakeReranker(), llm, threshold=None))


def test_ask_returns_citations(client: TestClient) -> None:
    r = client.post(
        "/ask", json={"question": "capital expenditure", "user": "admin", "config": "hybrid_rerank"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False
    assert body["citations"][0]["doc_name"] == "BANK_2022_10K"
    assert body["citations"][0]["page"] == 50
    assert body["hits"] and "rerank" in body["hits"][0]["scores"]


def test_ask_unknown_user_is_422(client: TestClient) -> None:
    r = client.post("/ask", json={"question": "x", "user": "mallory", "config": "bm25"})
    assert r.status_code == 422


def test_ask_unknown_config_is_422(client: TestClient) -> None:
    r = client.post("/ask", json={"question": "x", "user": "admin", "config": "magic"})
    assert r.status_code == 422


def test_map_is_filtered_by_user(client: TestClient) -> None:
    sectors = {
        p["sector"] for p in client.get("/map", params={"user": "analyst_financials"}).json()
    }
    assert sectors == {"Financials"}
    assert len(client.get("/map", params={"user": "admin"}).json()) == 72


def test_index_page_is_served(client: TestClient) -> None:
    r = client.get("/")
    assert (r.status_code == 200 and "<svg" in r.text.lower()) or "d3" in r.text.lower()


def test_scripts_are_served_locally(client: TestClient) -> None:
    page = client.get("/")
    assert "https://" not in page.text.split("<script", 1)[1]  # no third-party scripts
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/d3.min.js").status_code == 200


def test_a_model_failure_is_readable_json_without_internals(
    conn: psycopg.Connection, db_url: str
) -> None:
    class DownLLM:
        model = "down"

        def chat(self, messages: object, tools: object = None) -> ChatResponse:
            raise RuntimeError("secret-host:11434 refused")

    load_corpus(conn)
    app = create_app(db_url, FakeEmbedder(), FakeReranker(), DownLLM(), threshold=None)
    r = TestClient(app, raise_server_exceptions=False).post(
        "/ask", json={"question": "capital expenditure", "user": "admin", "config": "bm25"}
    )
    assert r.status_code == 503
    assert "answer" in r.json()["detail"]
    assert "secret-host" not in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_questions_do_not_share_the_models_at_the_same_time(
    conn: psycopg.Connection, db_url: str
) -> None:
    class Watched(FakeReranker):
        busy = False
        overlapped = False

        def score(self, query: str, texts: list[str]) -> list[float]:
            self.overlapped |= self.busy
            self.busy = True
            time.sleep(0.3)
            self.busy = False
            return super().score(query, texts)

    load_corpus(conn)
    reranker = Watched()
    llm = ScriptedLLM([ChatResponse(content="Capex was $1,577 [1].") for _ in range(3)])
    client = TestClient(create_app(db_url, FakeEmbedder(), reranker, llm, threshold=None))
    body = {"question": "capital expenditure", "user": "admin", "config": "hybrid_rerank"}
    with ThreadPoolExecutor(3) as pool:
        replies = list(pool.map(lambda _: client.post("/ask", json=body), range(3)))
    assert [r.status_code for r in replies] == [200, 200, 200]
    assert not reranker.overlapped


def test_map_failure_is_readable_json() -> None:
    down = "postgresql://nobody:x@127.0.0.1:1/none?connect_timeout=1"
    app = create_app(down, FakeEmbedder(), FakeReranker(), ScriptedLLM([]), threshold=None)
    r = TestClient(app, raise_server_exceptions=False).get("/map", params={"user": "admin"})
    assert r.status_code == 503 and r.json()["detail"]
