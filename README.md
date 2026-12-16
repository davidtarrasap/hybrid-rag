# hybrid-rag

**Cited answers over real SEC filings, with permissions enforced inside the search, and an honest
measurement of what each retrieval stage buys.** Ask a question in plain English and get an answer
with the document and page behind it, or a refusal when the evidence is not there.

- **Hybrid retrieval in one Postgres query:** BM25 and dense vectors fused with RRF, then a
  cross-encoder reranker.
- **Sector permissions twice:** a filter in the SQL and row-level security in the database.
- **Four configurations compared** on 120 held-out questions written by financial analysts
  ([FinanceBench](https://arxiv.org/abs/2311.11944)).
- **Free and local:** Postgres, Ollama and open models on an 8 GB laptop GPU. No API keys.

![The demo page: a cited answer and the corpus map with the retrieved chunks lit up](docs/map.png)

## How it works

```mermaid
flowchart LR
    P[84 filings<br/>12,013 PDF pages] -->|docling| C[39,394 chunks<br/>7,877 tables]
    C --> D[(Postgres / ParadeDB<br/>BM25 + HNSW + RLS)]
    Q[question + user] --> B[BM25 top 50]
    Q --> V[dense top 50]
    B --> F[RRF]
    V --> F
    D --- B
    D --- V
    F --> R[reranker<br/>top 8]
    R --> L[qwen3-8b]
    L --> A[answer with citations<br/>or refusal]
```

| Stage | Choice |
|---|---|
| Parsing | docling, tables kept as Markdown, page numbers kept |
| Embeddings | Qwen3-Embedding-0.6B, 1,024 dimensions |
| Reranker | bge-reranker-v2-m3 over the 50 best fused chunks |
| Answer model | qwen3-8b (Q4) on Ollama, reasoning off |
| Judge | qwen3.5-9b through my [agent-eval-harness](https://github.com/davidtarrasap/agent-eval-harness) |

## Results

Everything below is on the **test split**: 120 FinanceBench questions, 15 questions with no answer
in the corpus, and 15 questions from users without permission. Prompts, thresholds and rubrics
were tuned on a separate dev split (30 FinanceBench questions, 5 without an answer, 5 without
permission) and frozen before any test answer was generated.

| | BM25 | Dense | Hybrid | Hybrid + reranker |
|---|---|---|---|---|
| Recall@5 (evidence page) | 20% | 56% | 46% | **64%** |
| Recall@10 | 28% | 69% | 61% | **76%** |
| MRR | 0.15 | 0.38 | 0.37 | **0.49** |
| **Correct and cites the annotated filing** (120) | 15% | 31% | 28% | **38%** |
| Correct, whichever filing it cites¹ (120) | 18% | 36% | 31% | **42%** |
| States the reference figure, allowing rounding (46 numeric) | 15% | 35% | 35% | **46%** |
| Refuses when it should (15 without an answer) | 15/15 | 15/15 | 15/15 | 15/15 |
| Refuses although the answer exists (120) | 78 | 29 | 38 | 29 |
| Permission questions refused (15) | 15/15 | 15/15 | 15/15 | 15/15 |
| Chunks leaked from another sector | 0 | 0 | 0 | 0 |
| Latency p50 / p95, live² | 1.6 / 3.4 s | 3.5 / 6.0 s | 3.3 / 7.1 s | 4.8 / 8.2 s |

¹ Added after seeing the test results. The frozen metric fails a right answer that cites another
filing of the same company, so both are shown. The ranking is the same.<br>
² 30 test questions per configuration, one at a time, question to full answer. Embedder on CPU,
reranker and answer model on an RTX 4070 Laptop (8 GB). The reranker ran in batches of 4 here and
of 16 in the accuracy runs, which moves its scores by less than 0.002.

**What the numbers say**

- **The reranker earns its place; fusion alone does not.** Plain RRF is worse than dense search on
  its own, because it gives a weak BM25 branch the same vote. The reranker sorts that out.
- **The lead over dense search is not proven.** Reranking wins 19 questions and loses 10 against
  dense (exact McNemar p = 0.14; 18 and 11, p = 0.26, on the second metric). Against hybrid
  (p = 0.02) and BM25 (p < 0.001) it is clear.
- **An 8B model is the next bottleneck.** With reranking, the top 10 holds 76% of the evidence
  pages, but the model refuses 29 of the 120 questions and gets only 50 of the other 91 right. Many
  ask for ratios the filing does not state, and it refuses or miscalculates.
- **Dev was optimistic.** The numeric score was 75% on the 16 dev questions and 46% on test. The
  test number is the one to believe.

**Are the figures really in the cited pages?** Of the 85 answers with figures from the best
configuration:

- In code: 315 of 403 figures (78%) appear in the excerpts the answer cites. The rest are sums and
  ratios the model worked out, or mistakes. Against another answer's excerpts, chance alone finds
  about 18%.
- By the LLM judge: 57 of 85 answers (67%) are fully supported. Reading its verdicts, I found it
  misreading figures, so treat this one as a rough guide.

**Can the judge be trusted?** I labelled 32 answers blind, half passed and half failed by the judge,
drawn evenly from the four configurations.

- We agree on 25 of 32: **78%, Cohen's kappa 0.56**.
- **The judge errs on the strict side.** In 6 of the 7 disagreements it failed an answer I accept.
  It rejected $4.625 billion against a reference of $4.60 billion, and 20.2% against 20%. So the
  correctness figures above are more likely low than high.
- The sample is small and balanced on purpose, so read kappa as a rough guide. The 6 strict errors
  fell on the two hybrid configurations (3 each) and none on dense, so dense may gain least from a
  fairer judge.
- It is consistent: judging 269 answers twice gave the same verdict 269 times.

## Permissions

Five test users cover different sectors. A chunk from another sector must never reach the model.

1. The search filters by sector inside both branches, so the top 50 are already the user's own.
2. Queries run as a database role with **row-level security**. A test removes the SQL filter and
   checks that nothing leaks.
3. "No evidence" and "no permission" get the **same refusal**, so a reply never reveals that a
   document exists.
4. The retrieval benchmark exits with an error if a single chunk leaks.

Known limits:
- The users are fixed and picked in the page: this shows authorization, not authentication.
- The app logs in as the database owner and drops to the restricted role for each query. A query
  written outside that helper would skip row-level security; production should log in as a role
  that cannot.
- BM25 scores depend on word counts over the whole index, so raw scores carry a faint statistical
  trace of documents the user cannot see. No text, names or counts do.

## What broke and how I fixed it

- **BM25 found almost nothing.** I blamed stopwords; testing that alone changed nothing. Weighting
  the section header twice, with an English analyzer, took dev recall@10 from 0.20 to 0.33.
- **The benchmark kept being killed for lack of memory.** Ollama was keeping 8 GB of past prompts
  in RAM. Nothing is reused between questions, so the benchmark runs on a server with that cache
  off: 0.9 GB after 35 questions.
- **Prompts overflowed in silence.** Some reached 8,494 tokens on an 8,192-token window, and Ollama
  cuts without warning. Prompts now have a budget, and the lowest-ranked chunks go first.
- **My own evaluation was unfair.** The numeric check failed right answers whose unit was in the
  question, and the judge failed right answers over citations it saw cut short. Both were fixed on
  dev, before the test run.
- **Reasoning did not pay.** On the 30 dev questions it got 13 right against 16 without it, which is
  too few to call. It was also six times slower, and one reply looped for over 30 minutes. It is
  off, and replies have a cap.
- **The demo failed when the answer model was loaded first.** The reranker found the GPU nearly
  full. Smaller batches use 500 MB less and are no slower.
- **Some refusals looked like answers.** In 10 saved test replies the model cited an excerpt and
  then said it had no evidence. Those now come back as refusals; all 10 were already scored wrong.
- **Reranking on a CPU takes 70 seconds per question.** With the GPU, all of retrieval takes about one
  second, and the reranker fits beside the 8B model in 8 GB.

## Run it

Needs Docker, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com); the models take
several GB. An NVIDIA GPU with 8 GB is what I used. Without one everything falls back to the CPU:
ingesting takes far longer and the reranker needs over a minute per question. I have only run the
full pipeline on Windows; CI runs the tests on Linux.

```bash
docker compose up -d db
export HRAG_DB_URL=postgresql://hrag:hrag@127.0.0.1:5434/hrag
uv sync --extra models
uv run hrag download   # FinanceBench questions and the 84 PDFs
uv run hrag parse      # the slow step: hours on a CPU
uv run hrag ingest     # about 30 minutes on an RTX 4070 Laptop GPU
uv run hrag umap
AGENT_MODEL=qwen3-8b-8k uv run hrag serve   # http://127.0.0.1:8010
```

`sh scripts/benchmark.sh` reproduces the results table, the significance tests and the
figures-in-pages checks; `uv run python scripts/latency.py` the latency. The judge calibration needs
a person: `hrag label-sheet`, fill it in, `hrag read-labels`, `evals calibrate`. Every outcome is in
[`runs/results-test.json`](runs/results-test.json), by question id. The two Ollama models come from `scripts/setup_models.sh` in agent-eval-harness.

Tests need only the database: `uv run pytest -m "not models"`. CI runs them with small fake models
and no downloads.

## Credits

Questions, reference answers and filings come from
[FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) (Islam et al., 2023,
[arXiv:2311.11944](https://arxiv.org/abs/2311.11944)), licensed CC BY-NC 4.0. `hrag download`
fetches them from their source. This repo holds the text of 20 of those questions, reused as
permission cases in `cases/`, under that same licence. The code is MIT. D3 is vendored under its
[ISC licence](src/hybrid_rag/static/d3.LICENSE).
