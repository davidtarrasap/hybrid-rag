"""agent-eval-harness adapter: `hybrid_rag.harness_adapter:make_agent?config=bm25&user=admin`.

The trace exposes retrieval as a `retrieve` call (result: document, page and sector of every
chunk) and each citation as a `cite` call, so the harness's own checks and judge apply."""

import json
import os
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path

import psycopg

from agent_eval.llm import LLMClient
from agent_eval.trace import ToolCallRecord, Trace
from hybrid_rag.answer import answer, estimate_tokens
from hybrid_rag.llm import AnswerClient
from hybrid_rag.models import Embedder, Reranker, load_embedder, load_reranker, load_token_counter
from hybrid_rag.replay import Replay
from hybrid_rag.retrieve import CONFIGS, Config, Hit, search
from hybrid_rag.users import USERS

THRESHOLD_FILE = Path("config/threshold.json")


class RagAgent:
    def __init__(
        self,
        conn: psycopg.Connection,
        user: str,
        config: Config,
        embedder: Embedder | None,
        reranker: Reranker | None,
        llm: LLMClient,
        threshold: float | None,
        replay: Replay | None = None,
        count_tokens: Callable[[str], int] | None = None,
    ) -> None:
        self.conn, self.user = conn, user
        self.config: Config = config
        self.embedder, self.reranker, self.llm, self.threshold = embedder, reranker, llm, threshold
        self.replay = replay
        self.count_tokens = count_tokens or (embedder.count_tokens if embedder else estimate_tokens)

    def _retrieve(self, question: str) -> list[Hit]:
        if self.replay is not None:
            return self.replay.hits(self.conn, self.user, question, self.config)
        assert self.embedder is not None, "live retrieval needs an embedder"
        return search(self.conn, self.user, question, self.config, self.embedder, self.reranker)

    def run(self, user_message: str) -> Trace:
        t = time.perf_counter()
        try:
            hits = self._retrieve(user_message)
            # The threshold only applies where rerank scores exist.
            threshold = self.threshold if self.config == "hybrid_rerank" else None
            result = answer(user_message, hits, self.llm, threshold, self.count_tokens)
        except Exception as exc:  # the harness records errors instead of crashing the run
            return Trace(
                final_answer="",
                error=f"{type(exc).__name__}: {exc}",
                latency_s=time.perf_counter() - t,
            )
        retrieved = [
            {"doc_name": h.doc_name, "page": h.page, "sector": h.sector, "scores": h.scores}
            for h in hits
        ]
        calls = [
            ToolCallRecord(
                name="retrieve",
                arguments={"config": self.config, "user": self.user},
                result=json.dumps(retrieved),
            )
        ]
        calls += [
            ToolCallRecord(
                name="cite",
                arguments={"doc_name": c.doc_name, "page": c.page},
                result=c.snippet,
            )
            for c in result.citations
        ]
        return Trace(
            final_answer=result.text,
            tool_calls=calls,
            turns=1,
            usage=result.usage,
            latency_s=time.perf_counter() - t,
        )


@cache
def _models() -> tuple[Embedder, Reranker]:
    device = os.environ.get("HRAG_DEVICE", "cpu")  # the GPU belongs to the answer model
    return load_embedder(device), load_reranker(device)


@cache
def _shared() -> tuple[psycopg.Connection, LLMClient]:
    from hybrid_rag.db import connect

    return connect(), AnswerClient.from_env()


@cache
def _replay(path: str) -> tuple[Replay, Callable[[str], int]]:
    return Replay(Path(path)), load_token_counter()


def _threshold() -> float | None:
    if not THRESHOLD_FILE.exists():
        return None
    return float(json.loads(THRESHOLD_FILE.read_text(encoding="utf-8"))["threshold"])


def make_agent(config: str = "hybrid_rerank", user: str = "admin") -> RagAgent:
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {CONFIGS}")
    if user not in USERS:
        raise ValueError(f"user must be one of {sorted(USERS)}")
    conn, llm = _shared()
    saved = os.environ.get("HRAG_REPLAY")  # e.g. runs/retrieval-test.jsonl
    if saved:
        replay, count = _replay(saved)
        return RagAgent(
            conn,
            user,
            config,
            None,
            None,
            llm,
            _threshold(),
            replay,
            count,  # type: ignore[arg-type]
        )
    embedder, reranker = _models()
    return RagAgent(conn, user, config, embedder, reranker, llm, _threshold())  # type: ignore[arg-type]
