"""Latency one question at a time, answer model on GPU. Writes p50/p95 per config. Run it with
nothing else using the machine.

    uv run python scripts/latency.py [--questions 30] [--embed-device cpu] [--rerank-device cuda]
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from hybrid_rag.answer import answer
from hybrid_rag.db import connect
from hybrid_rag.download import load_questions
from hybrid_rag.evalsets import SEED, split
from hybrid_rag.harness_adapter import _threshold
from hybrid_rag.llm import AnswerClient
from hybrid_rag.models import load_embedder, load_reranker
from hybrid_rag.retrieve import CONFIGS, search


def percentiles(values: list[float]) -> dict[str, float]:
    cuts = statistics.quantiles(values, n=20, method="inclusive")
    return {"p50": round(statistics.median(values), 2), "p95": round(cuts[18], 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=int, default=30)
    parser.add_argument("--embed-device", default="cpu")
    parser.add_argument("--rerank-device", default="cuda")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=CONFIGS)
    parser.add_argument("--out", type=Path, default=Path("runs/latency.json"))
    args = parser.parse_args()
    n = args.questions

    _, test = split(load_questions(Path("data/financebench.parquet")))
    questions = [q.question for q in random.Random(SEED).sample(test, n)]
    embedder, reranker = load_embedder(args.embed_device), load_reranker(args.rerank_device)
    llm = AnswerClient.from_env()
    results = {}
    with connect() as conn:
        # Load every model before timing.
        warm = search(conn, "admin", questions[0], "hybrid_rerank", embedder, reranker)
        answer(questions[0], warm, llm, None, embedder.count_tokens)
        for config in args.configs:
            retrieve, total = [], []
            for question in questions:
                start = time.perf_counter()
                hits = search(conn, "admin", question, config, embedder, reranker)
                retrieve.append(time.perf_counter() - start)
                threshold = _threshold() if config == "hybrid_rerank" else None
                answer(question, hits, llm, threshold, embedder.count_tokens)
                total.append(time.perf_counter() - start)
            results[config] = {
                "questions": n,
                "devices": {"embedder": args.embed_device, "reranker": args.rerank_device},
                "retrieve_s": percentiles(retrieve),
                "total_s": percentiles(total),
            }
            print(config, results[config], flush=True)
            args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
