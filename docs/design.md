# Design: hybrid-rag

A cited-answer search engine over real SEC filings, built the way a company would build it and
measured like an experiment. What sets it apart from "chat with your PDFs": ugly documents
(financial tables), permissions enforced inside the search, and an honest comparison of four
retrieval configurations on human-written questions.

It is portfolio project 03 of `ai-engineering-lab` (see `../PROJECT.md`). The audience is
hiring teams for Applied AI / Forward Deployed Engineer roles. They look for numbers, not
demos; for reproducibility in one command; and for a written account of decisions and
failures.

## Goals

- Answer questions over the corpus with **citations to document and page**, and **refuse**
  when there is no evidence.
- **Hybrid retrieval**: BM25 + dense embeddings fused with RRF, plus a cross-encoder reranker.
- **Per-sector permissions applied in the search itself**, and guaranteed a second time by
  the database.
- **A measured comparison** of BM25-only, dense-only, hybrid and hybrid+rerank: retrieval
  recall@k and MRR, answer correctness and faithfulness, refusal behaviour, latency.
- **A 2D map (UMAP)** of the corpus where the chunks each method retrieves light up.
- Reproducible locally for free: `docker compose up` plus `uv run`, no API keys.

## Non-goals

- Real multi-tenancy, SSO or an identity provider. Test users are fixed and selected in the UI.
- Incremental sync with live sources (EDGAR crawling). The corpus is a fixed snapshot.
- Fine-tuning any model (that is project 05).
- A production frontend. The UI is a single page to demo and explore.

## Anti-goals (a failure even if it works)

- **Headline numbers on a weak dataset.** Every metric comes from the FinanceBench questions,
  which analysts wrote, plus our own unanswerable and permission cases, reported separately.
- **Permissions that only filter the answer.** If a chunk from another sector can reach the
  model's context, the design has failed, whatever the answer says.
- **Fabricated labels.** No AI-written label is presented as human. The cases we write
  ourselves are marked as authored by the project and reviewed by David.

## Constraints

- Hardware: RTX 4070 Laptop with 8 GB VRAM, 32 GB RAM, Windows 11. Disk C is tight.
- Everything free: local models (Ollama, Hugging Face), Docker, GitHub Actions.
- Downloads: PDFs are a few hundred MB. Models (docling layout models, embedder, reranker)
  add about 3 GB. The builder warns David before any single step that downloads more than
  2 GB.
- FinanceBench is CC BY-NC 4.0. The repo does **not** redistribute the PDFs or the dataset:
  a script downloads them from their source. The README credits FinanceBench (Islam et al.,
  2023, arXiv:2311.11944).
- Conventions of the lab: Python 3.12, uv, ruff (line length 100), pyright, pytest; code and
  README in English; `PROJECT.md` and `PLAN.md` in Spanish; Conventional Commits; public repo
  `davidtarrasap/hybrid-rag`.

## Corpus and evaluation data

**FinanceBench open sample** (`PatronusAI/financebench` on Hugging Face):

- 150 questions written by financial analysts, each with an answer, a justification and
  1–3 evidence items (document, page number, page text).
- 84 documents from 32 companies, 2015–2024: 10-K (112 questions), 10-Q (15), earnings
  releases (14) and 8-K (9). All 84 are indexed.
- Three question types, 50 each: metrics-generated, domain-relevant, novel-generated.
- Each row has `gics_sector`. Nine sectors: Consumer Discretionary (30 questions),
  Consumer Staples (23), Information Technology (22), Health Care (19), Industrials (19),
  Financials (13), Communication Services (9), Materials (9), Utilities (6).

The search runs over **all 84 documents**. The question names the company and the year, but
the retriever is not given a document filter: finding the right document is part of the test.

**Cases we add** (YAML, marked `source: project`; drafted by the builder, reviewed by David
before they count):

- **Unanswerable** (about 20): questions about the same companies whose answer is not in the
  corpus (a year not indexed, a metric the filings do not report, a company not in the
  corpus). The expected behaviour is a refusal.
- **Permission** (about 20): FinanceBench questions asked by a user whose coverage excludes
  that company's sector. The expected behaviour is a refusal, and no retrieved chunk may
  belong to an excluded sector.

## Permissions

- Sector comes from `gics_sector`, attached to every document and inherited by its chunks.
- Test users (fixed, defined in a seed file):
  - `analyst_tech`: Information Technology, Communication Services.
  - `analyst_consumer`: Consumer Discretionary, Consumer Staples.
  - `analyst_health_industrials`: Health Care, Industrials.
  - `analyst_financials`: Financials, Utilities, Materials.
  - `admin`: every sector. Used for the main FinanceBench runs.
- **Enforcement, layer 1 (the query):** both retrieval branches filter on the user's sectors
  inside the SQL, before ranking and `LIMIT`, so a user never gets fewer results because
  another sector's chunks were dropped afterwards.
- **Enforcement, layer 2 (the database):** row-level security on the chunks table. Each
  request runs in a transaction that sets the user's sectors (`SET LOCAL app.sectors = ...`)
  as a non-owner role; the policy hides rows outside them. A query with a missing filter
  still cannot leak.
- **The leak test** is a hard gate: for every permission case and every config, zero
  retrieved chunks from an excluded sector. Any leak fails CI.

## Approaches considered

| | How | Trade-off |
|---|---|---|
| **A. All in Postgres (chosen)** | ParadeDB image: `pg_search` for real BM25, `pgvector` for dense search, both in one database. RRF in SQL. RLS on top. | One store, filters inside both branches, the same Postgres-in-Docker pattern as project 02. Depends on the ParadeDB image; `pg_search` is AGPL, fine for a portfolio. |
| B. pgvector + BM25 in Python (`bm25s`) | BM25 index in memory, dense in Postgres, fused in Python. | Simplest, but BM25 lives outside the database, so permissions become a post-filter: leak risk and top-k starvation. Fails the core requirement. |
| C. Qdrant | Native hybrid with sparse vectors and payload filters. | Well solved, but one more service, its BM25 is approximated with sparse vectors, and it departs from project 02's stack. |

David picked A.

## Decided parts of the how

- **Storage and search:** ParadeDB Docker image, Postgres with `pg_search` and `pgvector`.
  - BM25 branch: `pg_search` BM25 index on chunk text; query with its match operator and
    score function.
  - Dense branch: `pgvector` HNSW index, cosine distance.
  - Hybrid: RRF with k = 60, each branch `ORDER BY ... LIMIT 50`, fused in one SQL
    statement with CTEs.
  - Rerank: a cross-encoder rescores the hybrid top 50; the top 8 go to the model.
- **PDF parsing:** `docling`. It keeps page numbers and turns tables into Markdown. Parsing
  runs once and is cached on disk (outside git) as docling JSON per document.
- **Chunking:** by document structure, never across a page boundary, so every chunk has one
  page number. Tables stay whole as Markdown (a very large table is split by rows, repeating
  the header). Target about 400 tokens per prose chunk with a small overlap. Each chunk
  carries a contextual header: company, document type, fiscal period, section title. The
  header is indexed but not shown in citations.
- **Embeddings:** Qwen3-Embedding-0.6B (fallback BGE-base if quality or speed disappoints),
  run locally with sentence-transformers.
- **Reranker:** BGE cross-encoder (`bge-reranker-v2-m3`, fp16).
- **Answer model:** `qwen3-8b-8k` through Ollama, thinking off by default, the same model as
  projects 01 and 02. Judge: `qwen3.5-9b-8k`.
- **GPU in phases.** The 8 GB GPU cannot hold embedder, reranker and answer model at once.
  - Ingestion: parse, then embed, as separate steps.
  - Evaluation: retrieve every question for every config, then rerank all, then generate all,
    then judge all. Each phase checkpoints its output to disk.
  - Interactive demo: embedder and reranker on CPU, answer model on GPU.
- **Answer contract:** the model gets numbered chunks and must cite them as `[n]`. The API
  maps each `[n]` to document and page. An answer with no valid citation is turned into a
  refusal. Refusal also happens when the best rerank score is below a threshold tuned on a
  held-out slice of the questions.
- **API:** FastAPI. `POST /ask {question, user, config}` returns the answer, citations
  (document, page, snippet) and the retrieved chunks with their scores per stage.
  `GET /map` returns the 2D coordinates.
- **UI:** in the repo, served by FastAPI as one static HTML page with plain JavaScript and D3.
  A user picker, a config picker, the answer with clickable citations, and the map with the
  retrieved chunks highlighted. No Node build step.
- **UMAP:** 2D coordinates for every chunk, computed once after embedding and stored in a
  column.
- **Evaluation and the harness:**
  - Retrieval metrics (recall@5, recall@10, MRR, all at page level: a hit is a chunk from the
    evidence document and page) are computed by this repo's own eval module.
  - Answer quality runs through `agent-eval-harness` (project 01). The RAG pipeline is
    wrapped as an agent adapter, each question becomes a case, and the rubric is the
    FinanceBench answer. The harness judge scores correctness; checks assert citations,
    refusals and no excluded sectors.
  - Reported per config: recall@k, MRR, answer correctness, refusal precision and recall on
    the unanswerable cases, leak count, p50/p95 latency.
- **CI (GitHub Actions):** lint, typecheck and tests on every push. Tests use a ParadeDB
  service container, a tiny fixture corpus and a deterministic fake embedder and reranker,
  so CI downloads no models. RLS and the leak gate are tested against the real database.

## Evaluation rules (settled after the builder check)

Calls marked *(builder's call)* were settled by the agent, not by David; he can overturn them.

- **Page mapping, validated not assumed.** FinanceBench `evidence_page_num` looks 0-indexed
  over the PDF (3M 2018 10-K, cash-flow statement at 59). Ingestion checks every evidence
  item: the page's parsed text must match `evidence_text_full_page` (fuzzy, normalised
  whitespace). Mismatches are searched at ±2 pages and resolved into a committed override
  table; any evidence still unmatched is reported and excluded from retrieval metrics, never
  silently counted. *(builder's call)*
- **Held-out split.** A fixed, seeded split stratified by question type: 30 FinanceBench
  questions and a quarter of the unanswerable cases form the dev set (threshold tuning,
  embedder check); 120 FinanceBench questions and the rest are the test set. Every reported
  number is on the test set only. *(builder's call)*
- **Permission cases.** Expected behaviour is the same refusal as an unanswerable question,
  with the same wording, so the system does not reveal that a document exists outside the
  user's coverage. Since the filter may leave high-scoring chunks from other companies, the
  answer prompt also requires the cited chunks to be about the entity and period asked; the
  citation check enforces it. A permission case passes only if it refuses **and** no
  retrieved chunk belongs to an excluded sector. They run for all four configs and are
  reported in aggregate, with the leak count per user. *(builder's call)*
- **Correctness.** FinanceBench answers are judged by the harness judge against the
  reference answer and justification. Numeric answers also get a deterministic check (the
  reference figure, normalised for units and rounding, appears in the answer); both are
  reported. **Faithfulness** is judged separately: does every sentence with a figure cite a
  chunk that contains it. *(builder's call)*
- **Harness reuse.** `agent-eval-harness` is a git dependency. The RAG pipeline is an agent
  adapter whose trace exposes the retrieved chunks as tool calls, so the harness's existing
  checks and judge apply. The pipeline's own phases (retrieve, rerank) checkpoint outside the
  harness and the adapter replays them; generation and judging use the harness's two-phase
  run. Adding a generic check to project 01, if needed, is allowed: it is David's own
  project. *(builder's call)*
- **Latency** comes from a separate sequential run of 30 test questions per config in the
  demo setup (embedder and reranker on CPU, model on GPU), reported as p50/p95. The batched
  GPU phases are not timed. *(builder's call)*
- **Embedder fallback.** On the dev set, switch to BGE-base only if it beats
  Qwen3-Embedding-0.6B on recall@10 by 5 points or more, or if embedding the corpus takes
  over 2 hours. *(builder's call)*

- **Human review (decided by David).** David reviews the ~40 project cases before they
  count, and labels about 30 judge-graded answers blind (`evals label`, then
  `evals calibrate`), as in project 01. The README reports the judge's accuracy and Cohen's
  kappa against him. Labels are his; the agent never fills them in.

## Risks the builder must check first

1. **`pg_search` and row-level security.** Whether the BM25 index scan respects RLS, and
   which ParadeDB version is current, must be verified in a spike before anything is built
   on it. If BM25 scans bypass RLS, keep layer 1 and enforce layer 2 through a
   `SECURITY BARRIER` view or a function that the application role is restricted to, and
   write that down in "What broke".
2. **docling throughput.** About 10,000 pages; time a few documents first and decide CPU or
   GPU from that.
3. **Ollama and torch sharing the GPU** during the interactive demo.

## Deliverables

- Repo `hybrid-rag` with ingestion CLI, API, UI, eval module, tests and CI.
- `docker compose up` for the database; `uv run` commands to download, ingest, serve and
  evaluate. One script reproduces the published results.
- README in English: diagram, results table, the map screenshot, decisions and trade-offs,
  "What broke and how I fixed it", credits and licence notes for FinanceBench.

## Left to the builder

- Exact chunk size and overlap, within the rules above.
- The rerank-score refusal threshold, tuned on a held-out slice and reported.
- Table naming, module layout and the CLI's command names.
- Map styling.
