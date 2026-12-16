"""The README's answer table from the saved runs, plus a text-free copy of every outcome
(runs/results-test.json). Needs the runs that scripts/benchmark.sh leaves in runs/."""

import json
from math import comb
from pathlib import Path

from hybrid_rag.retrieve import CONFIGS

BEST = "hybrid_rerank"
# How the model refuses. Some replies cite an excerpt first; they count as refusals too.
REFUSES = ("I can't find evidence", "I can\u2019t find evidence")


def cases(name: str) -> dict:
    run = json.loads(Path(f"runs/{name}.json").read_text(encoding="utf-8"))
    return {c["case_id"]: c["attempts"][0] for c in run["cases"]}


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> tuple[int, int, float]:
    """(only a right, only b right, exact two-sided p)."""
    only_a, only_b = sum(a[k] and not b[k] for k in a), sum(b[k] and not a[k] for k in a)
    n, low = only_a + only_b, min(only_a, only_b)
    return only_a, only_b, min(1.0, 2 * sum(comb(n, i) for i in range(low + 1)) / 2**n)


def main() -> None:
    strict: dict[str, dict[str, bool]] = {}
    any_filing: dict[str, dict[str, bool]] = {}
    out: dict[str, dict] = {}
    for config in CONFIGS:
        run, judged = cases(f"test-{config}-admin"), cases(f"test-{config}-admin-judgeall")
        out[config] = {
            k: {
                "passed": a["passed"],
                "judge_score": (judged[k]["verdict"] or {}).get("score"),
                "refused": any(r in a["trace"]["final_answer"] for r in REFUSES),
            }
            for k, a in run.items()
        }
        answerable = [k for k in run if k.startswith("financebench")]
        strict[config] = {k: run[k]["passed"] for k in answerable}
        any_filing[config] = {k: judged[k]["verdict"]["passed"] for k in answerable}
        refused = sum(out[config][k]["refused"] for k in answerable)
        n = len(answerable)
        no_answer = sum(a["passed"] for k, a in run.items() if k not in answerable)
        print(
            f"{config}: correct and cited {sum(strict[config].values())}/{n}, "
            f"correct {sum(any_filing[config].values())}/{n}, refused {refused}/{n}, "
            f"refused unanswerable {no_answer}"
        )
    for label, result in (("correct and cited", strict), ("correct", any_filing)):
        for config in CONFIGS:
            if config != BEST:
                lost, won, p = mcnemar(result[config], result[BEST])
                print(f"{label}: {BEST} vs {config}: +{won} -{lost}, p = {p:.4f}")
    Path("runs/results-test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
