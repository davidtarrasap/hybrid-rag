from collections import Counter
from pathlib import Path

from hybrid_rag.answer import REFUSAL
from hybrid_rag.download import Evidence, Question
from hybrid_rag.evalsets import (
    ProjectCase,
    harness_cases,
    load_project_cases,
    permission_cases,
    split,
)
from hybrid_rag.users import USERS

TYPES = ["metrics-generated", "domain-relevant", "novel-generated"]
SECTORS = ["Financials", "Industrials", "Health Care"]


def q(i: int) -> Question:
    return Question(
        id=f"fb_{i}",
        company="Acme",
        doc_name="ACME_2018_10K",
        question_type=TYPES[i % 3],
        question=f"q{i}?",
        answer=f"a{i}",
        justification="j",
        sector=SECTORS[i % 3],
        doc_type="10k",
        doc_period=2018,
        evidence=[Evidence(doc_name="ACME_2018_10K", page=i, text="t")],
    )


QUESTIONS = [q(i) for i in range(150)]


def test_split_is_deterministic_and_stratified() -> None:
    dev, test = split(QUESTIONS)
    assert (len(dev), len(test)) == (30, 120)
    assert split(QUESTIONS) == (dev, test)
    assert {x.id for x in dev}.isdisjoint({x.id for x in test})
    assert all(abs(n - 10) <= 1 for n in Counter(x.question_type for x in dev).values())


def test_unreviewed_cases_do_not_count(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    path.write_text(
        "- {id: u1, kind: unanswerable, user: admin, question: 'x?', reviewed: true}\n"
        "- {id: u2, kind: unanswerable, user: admin, question: 'y?', reviewed: false}\n",
        encoding="utf-8",
    )
    assert [c.id for c in load_project_cases(path)] == ["u1"]
    assert len(load_project_cases(path, include_unreviewed=True)) == 2


def test_permission_case_user_excludes_question_sector() -> None:
    cases = permission_cases(QUESTIONS[:12], n=6)
    assert len(cases) == 6
    by_id = {x.id: x for x in QUESTIONS}
    for c in cases:
        assert c.kind == "permission" and c.source_question is not None
        assert by_id[c.source_question].sector not in USERS[c.user]


def test_harness_cases_shape() -> None:
    proj = [
        ProjectCase(id="u1", kind="unanswerable", user="admin", question="x?", reviewed=True),
        ProjectCase(
            id="p1",
            kind="permission",
            user="analyst_tech",
            question="y?",
            source_question="fb_0",
            reviewed=True,
        ),
    ]
    cases = harness_cases(QUESTIONS[:2], proj)
    fb = cases[0]
    assert fb["id"] == "fb_0" and fb["input"] == "q0?"
    assert "a0" in fb["expect"]["rubric"] and "fb" in fb["tags"]
    assert "Do not grade citations" in fb["expect"]["rubric"]
    assert fb["expect"]["must_call"] == ["retrieve", "cite"]
    u = next(c for c in cases if c["id"] == "u1")
    assert u["expect"]["output_contains"] == [REFUSAL] and u["expect"]["must_not_call"] == ["cite"]
    p = next(c for c in cases if c["id"] == "p1")
    assert "user:analyst_tech" in p["tags"]


def test_project_split_sends_a_quarter_to_dev() -> None:
    from hybrid_rag.evalsets import project_split

    cases = [
        ProjectCase(id=f"u{i:02d}", kind="unanswerable", user="admin", question="x?")
        for i in range(20)
    ]
    dev, test = project_split(cases)
    assert (len(dev), len(test)) == (5, 15)
    assert project_split(list(reversed(cases))) == (dev, test)
