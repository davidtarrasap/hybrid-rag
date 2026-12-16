from agent_eval.llm import ChatResponse, ScriptedLLM
from hybrid_rag.answer import REFUSAL, answer, parse_citations
from hybrid_rag.retrieve import Hit


def hit(i: int, page: int, rerank: float = 5.0) -> Hit:
    return Hit(
        chunk_id=i,
        doc_name=f"DOC{i}",
        page=page,
        sector="Financials",
        kind="text",
        header="Bank | 10k | FY2022",
        text=f"fact number {i} on page {page}",
        scores={"rerank": rerank},
    )


HITS = [hit(1, 10), hit(2, 20), hit(3, 30)]


def llm(text: str) -> ScriptedLLM:
    return ScriptedLLM([ChatResponse(content=text)])


def test_valid_citations_map_to_doc_and_page() -> None:
    a = answer("q?", HITS, llm("Revenue was $5 million [2], up from $4 million [1]."), None)
    assert not a.refused
    assert [(c.n, c.doc_name, c.page) for c in a.citations] == [(2, "DOC2", 20), (1, "DOC1", 10)]


def test_out_of_range_citation_dropped_then_refuses() -> None:
    a = answer("q?", HITS, llm("Revenue was $9 million [9]."), None)
    assert a.refused and a.text == REFUSAL and a.citations == []


def test_parse_drops_only_invalid_citations() -> None:
    text, cites = parse_citations("A [1]. B [7]. C [3][1].", HITS)
    assert [c.n for c in cites] == [1, 3]
    assert "[7]" not in text


def test_low_rerank_score_refuses_without_calling_the_model() -> None:
    model = ScriptedLLM([])
    a = answer("q?", [hit(1, 10, rerank=-3.0)], model, threshold=0.0)
    assert a.refused and model.calls == []


def test_model_refusal_is_normalised() -> None:
    a = answer("q?", HITS, llm("I cannot find evidence for that in the documents."), None)
    assert a.refused and a.text == REFUSAL


def test_no_hits_refuses() -> None:
    model = ScriptedLLM([])
    a = answer("q?", [], model, None)
    assert a.refused and model.calls == []


def test_prompt_numbers_chunks_and_names_their_source() -> None:
    model = llm("x [1]")
    answer("What was revenue?", HITS, model, None)
    prompt = model.calls[0][-1]["content"]
    assert "[1]" in prompt and "DOC1" in prompt and "page 11" in prompt  # pages shown 1-based
    assert "What was revenue?" in prompt


def test_thinking_is_stripped() -> None:
    a = answer("q?", HITS, llm("<think>hmm</think>Revenue was $5 million [2]."), None)
    assert a.text == "Revenue was $5 million [2]."


def test_lowest_ranked_chunks_are_dropped_when_the_prompt_is_over_budget() -> None:
    # Ollama cuts an oversized prompt silently, so the pipeline has to fit the window itself.
    long = [h.model_copy(update={"text": f"chunk{h.chunk_id} " * 3000}) for h in HITS]
    model = llm("A fact [1]. Another one [3].")
    a = answer("q?", long, model, None, count_tokens=lambda t: len(t.split()))
    sent = model.calls[0][0]["content"]
    assert "chunk1 " in sent and "chunk3 " not in sent
    assert [c.n for c in a.citations] == [1]  # [3] was never shown to the model


def test_the_best_chunk_is_always_sent() -> None:
    long = [HITS[0].model_copy(update={"text": "word " * 9000})]
    model = llm("A fact [1].")
    assert not answer("q?", long, model, None, count_tokens=lambda t: len(t.split())).refused


def test_a_refusal_that_cites_something_is_still_a_refusal() -> None:
    text = f"Excerpt [1] covers another year. However, {REFUSAL}"
    a = answer("q?", HITS, llm(text), None)
    assert a.refused and a.text == REFUSAL and a.citations == []
    curly = "I can\u2019t find evidence for that in the excerpts [2]."
    assert answer("q?", HITS, llm(curly), None).refused
