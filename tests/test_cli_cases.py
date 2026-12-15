from pathlib import Path

import yaml

from hybrid_rag.evalsets import ProjectCase
from hybrid_rag.export import export_cases
from tests.test_evalsets import QUESTIONS


def test_export_writes_one_file_per_user(tmp_path: Path) -> None:
    project = [
        ProjectCase(id="u01", kind="unanswerable", user="admin", question="x?", reviewed=True),
        ProjectCase(id="u02", kind="unanswerable", user="admin", question="y?", reviewed=True),
        ProjectCase(
            id="perm_a",
            kind="permission",
            user="analyst_tech",
            question="z?",
            source_question="fb_0",
            reviewed=True,
        ),
        ProjectCase(
            id="perm_b",
            kind="permission",
            user="analyst_tech",
            question="w?",
            source_question="fb_1",
            reviewed=True,
        ),
    ]
    files = export_cases(QUESTIONS, project, "test", tmp_path)
    names = sorted(p.name for p in files)
    assert names == ["test-admin.yaml", "test-analyst_tech.yaml"]
    admin = yaml.safe_load((tmp_path / "test-admin.yaml").read_text(encoding="utf-8"))
    assert len([c for c in admin if c["id"].startswith("fb_")]) == 120
    assert {c["id"] for c in admin} >= {"u02"}  # u01 goes to dev (every fourth)
    tech = yaml.safe_load((tmp_path / "test-analyst_tech.yaml").read_text(encoding="utf-8"))
    assert [c["id"] for c in tech] == ["perm_b"]
