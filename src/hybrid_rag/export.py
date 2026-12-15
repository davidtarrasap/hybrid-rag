"""Write harness case files, one per user (the harness passes only the question to the agent,
so the user is fixed per run through the agent spec)."""

from collections import defaultdict
from pathlib import Path

import yaml

from hybrid_rag.download import Question
from hybrid_rag.evalsets import ProjectCase, harness_cases, project_split, split


def export_cases(
    questions: list[Question], project: list[ProjectCase], split_name: str, out_dir: Path
) -> list[Path]:
    dev, test = split(questions)
    pdev, ptest = project_split(project)
    chosen, chosen_project = (dev, pdev) if split_name == "dev" else (test, ptest)
    by_user: dict[str, list[dict]] = defaultdict(list)
    for case in harness_cases(chosen, chosen_project):
        user = next(t for t in case["tags"] if t.startswith("user:")).removeprefix("user:")
        by_user[user].append(case)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for user, cases in sorted(by_user.items()):
        path = out_dir / f"{split_name}-{user}.yaml"
        path.write_text(
            yaml.safe_dump(cases, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        paths.append(path)
    return paths
