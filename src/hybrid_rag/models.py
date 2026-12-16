"""Embedder and reranker behind small protocols. Real models run locally with
sentence-transformers; deterministic fakes (HRAG_FAKE_MODELS=1) keep tests and CI download-free."""

import hashlib
import os
import re
from collections.abc import Callable
from typing import Protocol

import numpy as np

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DIM = 1024

_WORD = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...
    def count_tokens(self, text: str) -> int: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class FakeEmbedder:
    """Hashed bag of words: texts sharing words end up close. Deterministic across runs."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in _words(text):
            h = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        n = np.linalg.norm(v)
        if n == 0:
            v[0] = 1.0
            return v
        return v / n

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return self._one(text)

    def count_tokens(self, text: str) -> int:
        return len(text.split())


class FakeReranker:
    """Share of query words found in the text."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(_words(query))
        return [len(q & set(_words(t))) / max(len(q), 1) for t in texts]


class QwenEmbedder:
    def __init__(self, device: str | None = None, batch_size: int = 16) -> None:
        from sentence_transformers import SentenceTransformer  # pyright: ignore[reportMissingImports]

        kwargs = {"torch_dtype": "float16"} if device != "cpu" else {}
        self.model = SentenceTransformer(EMBED_MODEL, device=device, model_kwargs=kwargs)
        self.dim = DIM
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            [text], prompt_name="query", normalize_embeddings=True, convert_to_numpy=True
        )[0]

    def count_tokens(self, text: str) -> int:
        """Qwen3 tokens: the answer model (qwen3-8b) shares this vocabulary."""
        return len(self.model.tokenizer(text, add_special_tokens=False)["input_ids"])


class BgeReranker:
    def __init__(self, device: str | None = None, batch_size: int = 4) -> None:
        # 500 MB less GPU memory than batches of 16 and no slower: it shares 8 GB with the LLM.
        from sentence_transformers import CrossEncoder  # pyright: ignore[reportMissingImports]

        kwargs = {"torch_dtype": "float16"} if device != "cpu" else {}
        self.model = CrossEncoder(RERANK_MODEL, device=device, model_kwargs=kwargs)
        self.batch_size = batch_size

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.predict([(query, t) for t in texts], batch_size=self.batch_size)
        return [float(s) for s in scores]


def fake_models() -> bool:
    return os.environ.get("HRAG_FAKE_MODELS", "0") == "1"


def _has_gpu() -> bool:
    if fake_models():
        return False
    import torch  # pyright: ignore[reportMissingImports]

    return torch.cuda.is_available()


def batch_device(choice: str, has_gpu: bool | None = None) -> str:
    """Where offline jobs (ingest, benchmark) run: "auto" takes the GPU if there is one."""
    if choice != "auto":
        return choice
    return "cuda" if (_has_gpu() if has_gpu is None else has_gpu) else "cpu"


def devices(has_gpu: bool | None = None) -> tuple[str, str]:
    """(embedder, reranker). Reranking 50 chunks takes over a minute on a laptop CPU and about a
    second on its GPU, where it fits beside the 8B answer model; one query embeds fast on CPU."""
    if has_gpu is None:
        has_gpu = _has_gpu()
    return (
        os.environ.get("HRAG_DEVICE") or "cpu",
        os.environ.get("HRAG_RERANK_DEVICE") or ("cuda" if has_gpu else "cpu"),
    )


def load_token_counter() -> Callable[[str], int]:
    """The embedder's token count without loading its weights."""
    if fake_models():
        return FakeEmbedder().count_tokens
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def load_embedder(device: str | None = None) -> Embedder:
    return FakeEmbedder() if fake_models() else QwenEmbedder(device)


def load_reranker(device: str | None = None) -> Reranker:
    return FakeReranker() if fake_models() else BgeReranker(device)
