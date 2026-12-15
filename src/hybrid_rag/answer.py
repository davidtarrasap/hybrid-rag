"""Cited answers. The model sees numbered chunks and must cite them as [n]; the API maps every
[n] to a document and page. No valid citation means no answer: the reply becomes a refusal."""

import re
import time
from importlib import resources

from pydantic import BaseModel

from agent_eval.llm import LLMClient
from agent_eval.trace import Usage
from hybrid_rag.retrieve import Hit

# One wording for "no evidence" and "no permission", so a refusal never reveals that a document
# exists outside the user's coverage.
REFUSAL = "I can't find evidence for that in the documents you have access to."

_CITE = re.compile(r"\[(\d+)\]")
_THINK = re.compile(r"<think>.*?</think>", re.S)


class Citation(BaseModel):
    n: int
    doc_name: str
    page: int  # 0-indexed, like FinanceBench
    snippet: str


class Answer(BaseModel):
    text: str
    citations: list[Citation]
    refused: bool
    hits: list[Hit]
    timings: dict[str, float] = {}
    usage: Usage = Usage()


def _template() -> str:
    return resources.files("hybrid_rag").joinpath("prompts/answer.md").read_text(encoding="utf-8")


def build_prompt(question: str, hits: list[Hit]) -> str:
    excerpts = "\n\n".join(
        f"[{i}] {h.doc_name}, page {h.page + 1} ({h.header})\n{h.text}"
        for i, h in enumerate(hits, 1)
    )
    return _template().format(refusal=REFUSAL, excerpts=excerpts, question=question)


def parse_citations(text: str, hits: list[Hit]) -> tuple[str, list[Citation]]:
    """Drop citations that point at no excerpt; return the cleaned text and the valid ones,
    in order of first appearance."""
    seen: dict[int, Citation] = {}

    def keep(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if not 1 <= n <= len(hits):
            return ""
        h = hits[n - 1]
        seen.setdefault(n, Citation(n=n, doc_name=h.doc_name, page=h.page, snippet=h.text[:240]))
        return m.group(0)

    cleaned = re.sub(r"[ \t]+([.,;])", r"\1", _CITE.sub(keep, text)).strip()
    return cleaned, list(seen.values())


def _refusal(hits: list[Hit], timings: dict[str, float]) -> Answer:
    return Answer(text=REFUSAL, citations=[], refused=True, hits=hits, timings=timings)


def answer(question: str, hits: list[Hit], llm: LLMClient, threshold: float | None) -> Answer:
    """Answer from `hits`, or refuse: no hits, best rerank score below `threshold`, or no valid
    citation in the model's reply."""
    timings: dict[str, float] = {}
    if not hits:
        return _refusal(hits, timings)
    if threshold is not None:
        best = max(h.scores.get("rerank", float("-inf")) for h in hits)
        if best < threshold:
            return _refusal(hits, timings)
    t = time.perf_counter()
    reply = llm.chat([{"role": "user", "content": build_prompt(question, hits)}])
    timings["generate_s"] = time.perf_counter() - t
    raw = _THINK.sub("", reply.content or "").strip()
    text, citations = parse_citations(raw, hits)
    if not citations:
        refusal = _refusal(hits, timings)
        refusal.usage = reply.usage
        return refusal
    return Answer(
        text=text,
        citations=citations,
        refused=False,
        hits=hits,
        timings=timings,
        usage=reply.usage,
    )
