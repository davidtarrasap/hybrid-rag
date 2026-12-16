"""Second looks at a finished run: a faithfulness pass by the judge, and a blind sheet of answers
for a person to label so the judge itself can be measured."""

import random
import re
from collections.abc import Callable

from agent_eval.calibration import HumanLabel
from agent_eval.cases import Case, Expectations
from agent_eval.runner import CaseResult, RunResult
from hybrid_rag.answer import REFUSAL
from hybrid_rag.evalsets import SEED
from hybrid_rag.numeric import figures
from hybrid_rag.retrieve import Hit

_CITE = re.compile(r"\[(\d+)\]")

FAITHFULNESS_RULES = (
    "Grade only whether the figures in the final answer are supported by the excerpts it cites. "
    "The excerpts below are complete; ignore the shortened tool output above.\n"
    "Pass (4-5) if every sentence with a figure cites an excerpt that contains that figure, or "
    "figures from which it follows by simple arithmetic. Rounding and unit changes are fine.\n"
    "Fail (1-3) if any figure is missing from the cited excerpts, belongs there to another "
    "company, period or line item, or has no citation.\n"
    "Do not grade whether the answer is right, complete or well written."
)


def faithfulness_run(
    run: RunResult, hits_for: Callable[[str], list[Hit]]
) -> tuple[RunResult, list[Case]]:
    """The answers that state a figure, unjudged and without the correctness checks, and the case
    that asks the judge about each. The harness cuts tool output at 400 characters, so the cited
    excerpts travel in the rubric."""
    kept: list[CaseResult] = []
    cases: list[Case] = []
    for result in run.cases:
        trace = result.attempts[0].trace
        if trace.final_answer == REFUSAL or not figures(trace.final_answer):
            continue
        hits = hits_for(result.input)
        cited = sorted({int(n) for n in _CITE.findall(trace.final_answer)})
        excerpts = "\n\n".join(
            f"[{n}] {h.doc_name}, page {h.page + 1} ({h.header})\n{h.text}"
            for n, h in ((n, hits[n - 1]) for n in cited)
        )
        rubric = f"{FAITHFULNESS_RULES}\n\nCited excerpts:\n{excerpts}"
        cases.append(
            Case(id=result.case_id, input=result.input, expect=Expectations(rubric=rubric))
        )
        attempt = result.attempts[0].model_copy(
            update={"checks": [], "verdict": None, "passed": False}
        )
        kept.append(result.model_copy(update={"rubric": rubric, "attempts": [attempt]}))
    return run.model_copy(update={"name": f"{run.name}-faithfulness", "cases": kept}), cases


def label_sample(runs: list[RunResult], per_cell: int = 4, seed: int = SEED) -> RunResult:
    """`per_cell` judged answers for every config and verdict, shuffled, each question once.
    Refusals are left out: labelling them says nothing about the judge."""
    rng = random.Random(seed)
    used: set[str] = set()
    picked: list[CaseResult] = []
    for run in runs:
        config = run.agent_spec.split("config=")[1].split("&")[0]
        for wanted in (True, False):
            pool = [
                c
                for c in run.cases
                if (v := c.attempts[0].verdict) is not None
                and v.passed is wanted
                and c.attempts[0].trace.final_answer != REFUSAL
                and c.case_id not in used
            ]
            for c in rng.sample(pool, min(per_cell, len(pool))):
                used.add(c.case_id)
                picked.append(c.model_copy(update={"case_id": f"{config}:{c.case_id}"}))
    rng.shuffle(picked)
    return runs[0].model_copy(update={"name": "label-sample", "cases": picked})


_SHEET_HEADER = """# Etiquetado a ciegas

¿La respuesta es correcta según la referencia? Escribe `bien` o `mal` detrás de cada `Etiqueta:`.
Si dudas, déjala en blanco y no cuenta.

- **bien**: da la cifra o la conclusión de la referencia. Vale redondear, cambiar de unidad o
  añadir datos que no cambien la conclusión.
- **mal**: da otra cifra, llega a otra conclusión o deja fuera algo que la pregunta pide.

Las citas y la redacción no cuentan.
"""


def render_sheet(sample: RunResult) -> str:
    """The sheet says nothing about which configuration answered or what the judge decided."""
    parts = [_SHEET_HEADER]
    for n, case in enumerate(sample.cases, 1):
        reference = (case.rubric or "").split("\nGrade only whether")[0]
        reference = reference.replace("The reference answer is: ", "**Referencia:** ")
        reference = reference.replace("\nJustification:", "\n\n**Justificación:**")
        parts.append(
            f"## {n}\n\n**Pregunta:** {case.input}\n\n{reference}\n\n"
            f"**Respuesta:** {case.attempts[0].trace.final_answer}\n\nEtiqueta:\n"
        )
    return "\n".join(parts)


def parse_sheet(text: str, sample: RunResult) -> list[HumanLabel]:
    """Labels from a filled sheet. Blank ones are skipped; anything unclear is an error."""
    found = re.findall(r"^Etiqueta:[ \t]*(.*?)[ \t]*$", text, re.M)
    if len(found) != len(sample.cases):
        raise ValueError(f"the sheet has {len(found)} labels, expected {len(sample.cases)}")
    labels = []
    for n, (raw, case) in enumerate(zip(found, sample.cases, strict=True), 1):
        value = raw.strip("`* ").lower()
        if not value:
            continue
        if value not in {"bien", "mal"}:
            raise ValueError(f"respuesta {n}: '{raw}' is neither 'bien' nor 'mal'")
        labels.append(HumanLabel(case_id=case.case_id, attempt=0, passed=value == "bien"))
    return labels
