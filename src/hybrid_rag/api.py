"""FastAPI service: cited answers for a test user, and the corpus map that user may see."""

import logging
import threading
from importlib import resources
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, field_validator

from agent_eval.llm import LLMClient
from hybrid_rag.answer import Answer, answer
from hybrid_rag.db import as_user, connect
from hybrid_rag.models import Embedder, Reranker
from hybrid_rag.retrieve import search
from hybrid_rag.users import USERS

log = logging.getLogger("hybrid_rag")

# Everything is served from this process (D3 is vendored); inline styles are the page's own.
CSP = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"


class AskRequest(BaseModel):
    question: str
    user: str
    config: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank"

    @field_validator("user")
    @classmethod
    def known_user(cls, v: str) -> str:
        if v not in USERS:
            raise ValueError(f"unknown user; one of {sorted(USERS)}")
        return v

    @field_validator("question")
    @classmethod
    def short_question(cls, v: str) -> str:
        if not v.strip() or len(v) > 2000:
            raise ValueError("question must be 1-2000 characters")
        return v


class MapPoint(BaseModel):
    chunk_id: int
    x: float
    y: float
    doc_name: str
    sector: str


def _static(name: str) -> str:
    return resources.files("hybrid_rag").joinpath(f"static/{name}").read_text(encoding="utf-8")


def create_app(
    db_url: str | None,
    embedder: Embedder,
    reranker: Reranker,
    llm: LLMClient,
    threshold: float | None,
) -> FastAPI:
    app = FastAPI(title="hybrid-rag")
    # One tokenizer, one GPU: requests run in threads, so questions take turns.
    one_at_a_time = threading.Lock()

    @app.post("/ask")
    def ask(req: AskRequest) -> Answer:
        try:
            with one_at_a_time, connect(db_url) as conn:
                hits = search(
                    conn,
                    req.user,
                    req.question,
                    req.config,
                    embedder,
                    reranker if req.config == "hybrid_rerank" else None,
                )
                limit = threshold if req.config == "hybrid_rerank" else None
                return answer(req.question, hits, llm, limit, embedder.count_tokens)
        except Exception as exc:  # database, GPU or Ollama: details go to the log, not the user
            log.exception("ask failed")
            raise HTTPException(503, "Could not answer right now. Check the server log.") from exc

    @app.get("/map")
    def corpus_map(user: str) -> list[MapPoint]:
        if user not in USERS:
            return []
        try:
            with connect(db_url) as conn, as_user(conn, user) as cur:
                rows = cur.execute(
                    "SELECT id, umap_x, umap_y, doc_name, sector FROM chunks "
                    "WHERE umap_x IS NOT NULL AND sector = ANY(%s)",
                    (sorted(USERS[user]),),
                ).fetchall()
        except Exception as exc:
            log.exception("map failed")
            raise HTTPException(503, "Could not load the map. Check the server log.") from exc
        return [MapPoint(chunk_id=r[0], x=r[1], y=r[2], doc_name=r[3], sector=r[4]) for r in rows]

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["content-security-policy"] = CSP
        response.headers["x-content-type-options"] = "nosniff"
        return response

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _static("index.html")

    @app.get("/{name}.js")
    def script(name: Literal["app", "d3.min"]) -> Response:
        return Response(_static(f"{name}.js"), media_type="text/javascript")

    return app


def app_from_env() -> FastAPI:
    """`uvicorn hybrid_rag.api:app_from_env --factory`: real models on `models.devices()`."""
    from hybrid_rag.harness_adapter import _threshold
    from hybrid_rag.llm import AnswerClient
    from hybrid_rag.models import devices, load_embedder, load_reranker

    embed_on, rerank_on = devices()
    return create_app(
        None,
        load_embedder(embed_on),
        load_reranker(rerank_on),
        AnswerClient.from_env(),
        _threshold(),
    )
