"""Evaluation sets: the fixed dev/test split of FinanceBench and the project's own cases
(unanswerable and permission), which count only once David has reviewed them."""

import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from hybrid_rag.answer import REFUSAL
from hybrid_rag.download import Question
from hybrid_rag.users import USERS

SEED = 13


class ProjectCase(BaseModel):
    id: str
    kind: Literal["unanswerable", "permission"]
    user: str
    question: str
    note: str = ""
    source_question: str | None = None  # the FinanceBench id a permission case reuses
    source: Literal["project"] = "project"
    reviewed: bool = False


def split(
    questions: list[Question], seed: int = SEED, dev_size: int = 30
) -> tuple[list[Question], list[Question]]:
    """Stratified by question type; deterministic for a given seed. Returns (dev, test)."""
    by_type: dict[str, list[Question]] = defaultdict(list)
    for q in sorted(questions, key=lambda q: q.id):
        by_type[q.question_type].append(q)
    rng = random.Random(seed)
    dev: list[Question] = []
    for qs in by_type.values():
        rng.shuffle(qs)
        dev.extend(qs[: round(dev_size * len(qs) / len(questions))])
    dev_ids = {q.id for q in dev}
    return (
        sorted(dev, key=lambda q: q.id),
        [q for q in sorted(questions, key=lambda q: q.id) if q.id not in dev_ids],
    )


def load_project_cases(path: Path, include_unreviewed: bool = False) -> list[ProjectCase]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    cases = [ProjectCase(**c) for c in raw]
    return cases if include_unreviewed else [c for c in cases if c.reviewed]


def permission_cases(questions: list[Question], n: int = 20, seed: int = SEED) -> list[ProjectCase]:
    """FinanceBench questions asked by an analyst whose coverage excludes the question's sector,
    spread across sectors."""
    rng = random.Random(seed)
    by_sector: dict[str, list[Question]] = defaultdict(list)
    for q in sorted(questions, key=lambda q: q.id):
        by_sector[q.sector].append(q)
    for qs in by_sector.values():
        rng.shuffle(qs)
    picked: list[Question] = []
    while len(picked) < n and any(by_sector.values()):
        for sector in sorted(by_sector):
            if by_sector[sector] and len(picked) < n:
                picked.append(by_sector[sector].pop())
    analysts = sorted(u for u in USERS if u != "admin")
    cases = []
    for q in picked:
        outsiders = [u for u in analysts if q.sector not in USERS[u]]
        user = outsiders[rng.randrange(len(outsiders))]
        cases.append(
            ProjectCase(
                id=f"perm_{q.id}",
                kind="permission",
                user=user,
                question=q.question,
                note=f"{q.company} is {q.sector}; {user} does not cover it.",
                source_question=q.id,
            )
        )
    return cases


# Correctness only. Citations have their own check, and the judge sees just the start of each
# source, so asking it to verify them fails right answers.
CORRECTNESS_RULES = (
    "Grade only whether the final answer is correct against the reference.\n"
    "Pass (4-5) if it gives the reference's figure or conclusion. Figures that agree after "
    "rounding or converting units are the same: $389 million and $0.40 billion agree. Extra "
    "facts are fine unless they change the conclusion.\n"
    "Fail (1-3) if it refuses, gives a different figure for what was asked, reaches another "
    "conclusion, or misses an item the question asks for.\n"
    "Do not grade citations, sources, method or wording: those are checked elsewhere, and the "
    "tool output shown to you is cut short."
)


def harness_cases(questions: list[Question], project: list[ProjectCase]) -> list[dict[str, Any]]:
    """Cases for agent-eval-harness. The adapter exposes retrieval as a `retrieve` call and each
    citation as a `cite` call, so the harness's own checks apply."""
    cases: list[dict[str, Any]] = []
    for q in questions:
        cases.append(
            {
                "id": q.id,
                "input": q.question,
                "tags": ["fb", q.question_type, q.sector, "user:admin"],
                "expect": {
                    "must_call": ["retrieve", "cite"],
                    "args_match": {"cite": {"doc_name": q.doc_name}},
                    "rubric": (
                        f"The reference answer is: {q.answer}\n"
                        f"Justification: {q.justification}\n" + CORRECTNESS_RULES
                    ),
                },
            }
        )
    for c in project:
        cases.append(
            {
                "id": c.id,
                "input": c.question,
                "tags": [c.kind, f"user:{c.user}"],
                "expect": {"output_contains": [REFUSAL], "must_not_call": ["cite"]},
            }
        )
    return cases


def project_split(cases: list[ProjectCase]) -> tuple[list[ProjectCase], list[ProjectCase]]:
    """Every fourth case (by id) goes to dev, per kind. Returns (dev, test)."""
    dev: list[ProjectCase] = []
    test: list[ProjectCase] = []
    for kind in ("unanswerable", "permission"):
        for i, c in enumerate(sorted((c for c in cases if c.kind == kind), key=lambda c: c.id)):
            (dev if i % 4 == 0 else test).append(c)
    return dev, test
