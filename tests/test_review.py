from datetime import UTC, datetime

import pytest

from agent_eval.calibration import calibrate
from agent_eval.judge import JudgeVerdict
from agent_eval.runner import Attempt, CaseResult, RunResult
from agent_eval.trace import Trace
from hybrid_rag.answer import REFUSAL
from hybrid_rag.retrieve import Hit
from hybrid_rag.review import faithfulness_run, label_sample, parse_sheet, render_sheet


def attempt(answer: str, passed: bool | None = True) -> Attempt:
    verdict = (
        None
        if passed is None
        else JudgeVerdict(score=5 if passed else 1, passed=passed, reasoning="because-judge")
    )
    return Attempt(
        trace=Trace(final_answer=answer), checks=[], verdict=verdict, passed=bool(passed)
    )


def run(config: str, answers: dict[str, Attempt]) -> RunResult:
    return RunResult(
        name=f"test-{config}-admin",
        agent_spec=f"x?config={config}",
        model="m",
        created_at=datetime(2026, 12, 16, tzinfo=UTC),
        repeats=1,
        cases=[
            CaseResult(
                case_id=i,
                input=f"question {i}",
                tags=["fb"],
                rubric="The reference answer is: 5\nJustification: it says so\nGrade only whether",
                attempts=[a],
            )
            for i, a in answers.items()
        ],
    )


def hit(text: str) -> Hit:
    return Hit(
        chunk_id=1, doc_name="D", page=3, sector="S", kind="text", header="H", text=text, scores={}
    )


def test_faithfulness_shows_the_judge_the_whole_text_of_cited_chunks_only() -> None:
    long = "x " * 600 + "Capex was $1,577."
    source = run("hybrid_rerank", {"a": attempt("Capex was $1,577 [2].")})
    filtered, cases = faithfulness_run(source, lambda q: [hit("not cited"), hit(long)])
    assert [c.id for c in cases] == ["a"]
    rubric = cases[0].expect.rubric or ""
    assert f"[2] D, page 4 (H)\n{long}" in rubric
    assert "not cited" not in rubric
    assert "reference answer" not in rubric  # faithfulness is not correctness
    assert filtered.cases[0].attempts[0].verdict is None


def test_faithfulness_skips_refusals_and_answers_without_figures() -> None:
    source = run(
        "hybrid_rerank",
        {
            "refused": attempt(REFUSAL, False),
            "prose": attempt("Las Vegas had the highest share [1]."),
            "year": attempt("It grew in 2022 [1]."),
            "figure": attempt("It grew 12.5% [1]."),
        },
    )
    filtered, cases = faithfulness_run(source, lambda q: [hit("t")])
    assert [c.id for c in cases] == ["figure"]
    assert [c.case_id for c in filtered.cases] == ["figure"]


def labelled_runs() -> list[RunResult]:
    return [
        run(
            c,
            {
                **{f"p{i}": attempt(f"good {i}", True) for i in range(10)},
                **{f"f{i}": attempt(f"bad {i}", False) for i in range(10)},
                "refused": attempt(REFUSAL, False),
                "unjudged": attempt("nothing", None),
            },
        )
        for c in ("bm25", "dense", "hybrid", "hybrid_rerank")
    ]


def test_label_sample_is_balanced_and_never_repeats_a_question() -> None:
    sample = label_sample(labelled_runs(), per_cell=2)
    assert len(sample.cases) == 16
    for c in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        verdicts = [
            x.attempts[0].verdict.passed  # type: ignore[union-attr]
            for x in sample.cases
            if x.case_id.startswith(f"{c}:")
        ]
        assert sorted(verdicts) == [False, False, True, True]
    questions = [x.input for x in sample.cases]
    assert len(set(questions)) == len(questions)
    assert all(x.attempts[0].trace.final_answer != REFUSAL for x in sample.cases)
    assert sample == label_sample(labelled_runs(), per_cell=2)


def test_the_sheet_hides_the_judge_and_the_config() -> None:
    sheet = render_sheet(label_sample(labelled_runs(), per_cell=2))
    for secret in ("because-judge", "bm25", "dense", "hybrid", "score"):
        assert secret not in sheet
    assert sheet.count("\nEtiqueta:") == 16
    assert "Grade only whether" not in sheet


def test_a_filled_sheet_round_trips_to_calibration() -> None:
    sample = label_sample(labelled_runs(), per_cell=2)
    lines, n = [], 0
    for line in render_sheet(sample).splitlines():
        if line.startswith("Etiqueta:"):
            n += 1
            # 1 is left blank; the others agree with the judge
            passed = sample.cases[n - 1].attempts[0].passed
            line = "Etiqueta:" if n == 1 else f"Etiqueta: {'BIEN' if passed else 'mal'}"
        lines.append(line)
    labels = parse_sheet("\n".join(lines), sample)
    assert len(labels) == 15
    stats = calibrate(sample, labels)
    assert (stats.n, stats.accuracy) == (15, 1.0)


def test_an_unknown_label_is_an_error_not_a_guess() -> None:
    sample = label_sample(labelled_runs(), per_cell=1)
    sheet = render_sheet(sample).replace("\nEtiqueta:", "\nEtiqueta: quizás", 1)
    with pytest.raises(ValueError, match="respuesta 1"):
        parse_sheet(sheet, sample)
