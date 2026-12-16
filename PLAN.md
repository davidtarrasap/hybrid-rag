# hybrid-rag — plan de implementación

> **Para agentes:** SUB-SKILL OBLIGATORIA: superpowers:subagent-driven-development (recomendada) o superpowers:executing-plans, tarea a tarea. Los pasos usan casillas (`- [ ]`).

**Objetivo:** buscador con respuestas citadas sobre los 84 documentos SEC de FinanceBench, con búsqueda híbrida (BM25 + embeddings + RRF + reranker), permisos por sector dentro de la búsqueda y una comparativa medida de cuatro configuraciones.

**Arquitectura:** ParadeDB (Postgres con `pg_search` y `pgvector`) guarda fragmentos con sector; cada consulta corre en una transacción con `SET LOCAL app.sectors` bajo un rol sin privilegios y RLS. La ingesta (descarga → docling → troceado → embeddings → UMAP) es offline y por fases. La evaluación de recuperación es propia; la de respuestas usa `agent-eval-harness` (proyecto 01) mediante un adaptador.

**Stack:** Python 3.12, uv, ruff, pyright, pytest; psycopg 3; docling; sentence-transformers (Qwen3-Embedding-0.6B, bge-reranker-v2-m3); umap-learn; FastAPI; D3 sin build; Ollama (`qwen3-8b-8k`, juez `qwen3.5-9b-8k`); Docker; GitHub Actions.

**Spec:** `docs/design.md` (aprobado por David el 15-12-2026).

## Restricciones globales

- Repo propio `davidtarrasap/hybrid-rag`, público al cerrar. Código, comentarios, README y commits (Conventional Commits) en inglés; `PROJECT.md` y `PLAN.md` en español.
- Commits terminan con `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Python 3.12, `uv`, ruff (line length 100), pyright, pytest (asyncio auto).
- Todo gratis y local. Avisar a David antes de cualquier paso que descargue más de 2 GB (en total, unos 3 GB de modelos y unos cientos de MB de PDFs).
- FinanceBench es CC BY-NC 4.0: **no** se suben PDFs ni el dataset; `data/` va en `.gitignore`. El README da el crédito (Islam et al., 2023, arXiv:2311.11944).
- RRF k = 60; cada rama `LIMIT 50`; el reranker reordena el top 50 y pasan 8 al modelo.
- Usuarios: `analyst_tech` (Information Technology, Communication Services), `analyst_consumer` (Consumer Discretionary, Consumer Staples), `analyst_health_industrials` (Health Care, Industrials), `analyst_financials` (Financials, Utilities, Materials), `admin` (todos).
- Negativa única, también para falta de permiso: `REFUSAL = "I can't find evidence for that in the documents you have access to."`
- Split fijo con semilla 13, estratificado por `question_type`: 30 preguntas dev, 120 test; un cuarto de los casos propios a dev. Todo número publicado es de test.
- Las etiquetas humanas son de David. El agente nunca las rellena ni las presenta como humanas.
- La CI no descarga modelos: embedder y reranker falsos y deterministas, corpus de fixture, ParadeDB como service container.

## Foco de revisión

1. **Usuario sin ningún sector o con sectores vacíos** → debe recibir la negativa y cero fragmentos, nunca "sin filtro". Test en tarea 6.
2. **Cita `[n]` fuera de rango o inventada** (`[9]` con 8 fragmentos) → se descarta; si no queda ninguna válida, negativa. Test en tarea 7.
3. **Tabla enorme en una página** (más de 2.000 tokens) → se parte por filas repitiendo la cabecera, sin cruzar página. Test en tarea 4.
4. **Pregunta con caracteres de la sintaxis de consulta de `pg_search`** (`"`, `:`, `(`, `-`) → no rompe la consulta ni permite inyectar operadores. Test en tarea 6.
5. **Evidencia de FinanceBench que no casa con ninguna página** → se reporta y se excluye de las métricas, no cuenta como fallo ni como acierto. Test en tarea 3.

---

### Tarea 0: Spike ParadeDB + RLS (desechable)

**Ficheros:** `scratch/spike_rls.sql` (no se commitea), resultado en `docs/spike-rls.md`.

- [x] Arrancar la imagen actual de ParadeDB (`paradedb/paradedb:<última estable>`) en el puerto 5434 y anotar versión de `pg_search` y `pgvector`.
- [x] Crear tabla con `sector`, índice BM25 e índice HNSW; habilitar RLS con política `sector = ANY(string_to_array(current_setting('app.sectors', true), ','))`; rol `app_user` sin `BYPASSRLS` y que no es dueño.
- [x] Comprobar como `app_user`, con `SET LOCAL app.sectors='A'`: (a) búsqueda BM25 sin `WHERE` sobre sector devuelve solo A; (b) búsqueda vectorial ídem; (c) sin `app.sectors` no devuelve nada. Anotar los `EXPLAIN`.
- [x] Escribir `docs/spike-rls.md`: versión, resultado (a/b/c) y la decisión. Si (a) falla: la capa 2 pasa a una función `SECURITY DEFINER` que es la única vía del rol a los fragmentos; anotar como `Ruling` y en "What broke".

Esperado: un documento de media página con la decisión. Sin tests.

### Tarea 1: Esqueleto del repo, esquema y RLS

**Ficheros:**
- Crear: `pyproject.toml`, `.gitignore`, `.env.example`, `docker-compose.yml`, `LICENSE` (MIT), `src/hybrid_rag/__init__.py`, `src/hybrid_rag/db.py`, `src/hybrid_rag/schema.sql`, `src/hybrid_rag/users.py`, `tests/conftest.py`, `tests/test_db.py`, `.github/workflows/ci.yml`
- `git init` en `03-hybrid-rag/`, primer commit con `docs/design.md`, `PROJECT.md` y `PLAN.md`.

**Interfaces (produce):**
- `users.USERS: dict[str, frozenset[str]]` (los cinco usuarios de las restricciones globales).
- `db.connect(url: str | None = None) -> psycopg.Connection` (por defecto `HRAG_DB_URL`, `postgresql://hrag:hrag@127.0.0.1:5434/hrag`).
- `db.apply_schema(conn) -> None` (idempotente).
- `db.as_user(conn, user: str) -> ContextManager[psycopg.Cursor]`: abre transacción, `SET LOCAL ROLE hrag_app`, `SET LOCAL app.sectors = ...`; lanza `KeyError` si el usuario no existe.
- Tablas: `documents(doc_name pk, company, doc_type, doc_period, sector)`, `chunks(id bigserial pk, doc_name fk, page int, kind text, header text, text text, embedding vector(1024), umap_x real, umap_y real, sector text)`; índices BM25 sobre `header || text` y HNSW coseno sobre `embedding`; RLS en `chunks` según el spike.

- [x] **Paso 1: tests que fallan** en `tests/test_db.py` (saltan si no hay base de datos, como en 02):
  - `test_schema_is_idempotent`: `apply_schema` dos veces sin error.
  - `test_user_sees_only_own_sectors`: insertar 2 fragmentos (sector `Financials`, `Utilities`... y uno `Health Care`); con `as_user(conn, "analyst_financials")`, `SELECT count(*) FROM chunks` = 2.
  - `test_unknown_user_raises`: `as_user(conn, "nobody")` → `KeyError`.
  - `test_no_sectors_setting_sees_nothing`: como `hrag_app` sin `app.sectors` → 0 filas.
- [x] **Paso 2:** `docker compose up -d db` y `uv run pytest tests/test_db.py -v` → FAIL (módulo no existe).
- [x] **Paso 3:** implementar `db.py`, `schema.sql`, `users.py`, compose (ParadeDB en 5434, versión fijada del spike) y CI (ruff, pyright, pytest con service container ParadeDB).
- [x] **Paso 4:** `uv run pytest -v && uv run ruff check . && uv run pyright` → todo verde.
- [x] **Paso 5:** commit `feat: add schema with sector row-level security`.

### Tarea 2: Descarga de FinanceBench y manifiesto

**Ficheros:** crear `src/hybrid_rag/download.py`, `src/hybrid_rag/cli.py` (Typer, comando `hrag`), `tests/test_download.py`, `tests/fixtures/financebench_mini.parquet` (5 filas creadas en el test, sin datos reales copiados).

**Interfaces (produce):**
- `download.Question` (pydantic): `id, company, doc_name, question_type, question, answer, justification, sector, doc_type, doc_period, evidence: list[Evidence]`; `Evidence`: `doc_name, page: int, text: str`.
- `download.load_questions(parquet: Path) -> list[Question]`.
- `download.documents(questions) -> list[Document]` (84 en el real; sector desde `gics_sector`).
- `hrag download [--data data/]`: baja el parquet de HF y los PDFs de `github.com/patronus-ai/financebench/tree/main/pdfs`, solo los referenciados; salta los ya descargados; imprime MB totales.

- [x] Tests: `test_load_questions_maps_fields` (evidencia con página y texto), `test_documents_are_unique_with_sector`, `test_pdf_url_for_doc` (`3M_2018_10K` → URL raw de GitHub). Ver fallar, implementar, ver pasar.
- [x] Ejecutar `uv run hrag download` real. Esperado: 84 PDFs, 150 preguntas, unos cientos de MB (si pasa de 2 GB, parar y avisar).
- [x] Commit `feat: download FinanceBench questions and filings`.

### Tarea 3: Parseo con docling y validación de páginas

**Ficheros:** crear `src/hybrid_rag/parse.py`, `src/hybrid_rag/pages.py`, `src/hybrid_rag/page_overrides.yaml` (se commitea; solo documento y páginas, sin texto del corpus), `tests/test_pages.py`, `tests/test_parse.py`.

**Interfaces (produce):**
- `parse.Block`: `page: int` (0-indexed, como FinanceBench), `kind: Literal["text","table","heading"]`, `text: str` (tablas en Markdown), `section: str | None`.
- `parse.parse_pdf(path: Path, cache_dir: Path) -> list[Block]` (cachea JSON de docling por documento; si existe, no reparsea).
- `pages.match_evidence(blocks_by_page: dict[int, str], ev: Evidence, window: int = 2) -> int | None`: página validada o `None`. Normaliza espacios y compara por similitud (`rapidfuzz` ratio ≥ 80 sobre el texto completo de la página).
- `pages.validate_all(...) -> PageReport` con `matched`, `shifted: dict[(doc,page), page]`, `unmatched: list`; `hrag validate-pages` escribe `page_overrides.yaml` e imprime el resumen.

- [x] Tests (texto sintético, sin docling): `test_exact_page_matches`, `test_shifted_page_is_found_within_window` (+1 → corregida), `test_unmatched_evidence_returns_none` (Foco 5), `test_whitespace_is_normalised`.
- [x] `test_parse.py` marcado `@pytest.mark.models` (se salta en CI): un PDF de una página generado con `reportlab` en el test con una tabla → un bloque `table` con `|` y página 0.
- [x] Cronometrar docling en 3 documentos reales (CPU y GPU) y anotarlo en `PROJECT.md`; decidir dispositivo. **Avisar a David antes si los modelos de docling + torch superan 2 GB.**
- [x] Parsear los 84 (`uv run hrag parse`, en segundo plano, con checkpoint por documento) y `uv run hrag validate-pages`. Esperado: resumen matched/shifted/unmatched; los unmatched se anotan.
- [x] Commit `feat: parse filings with docling and validate evidence pages`.

### Tarea 4: Troceado

**Ficheros:** crear `src/hybrid_rag/chunking.py`, `tests/test_chunking.py`.

**Interfaces (produce):**
- `chunking.Chunk`: `doc_name, page, kind, header, text`.
- `chunking.chunk_document(doc: Document, blocks: list[Block], target_tokens: int = 400, overlap_tokens: int = 50, max_table_tokens: int = 1500) -> list[Chunk]`.
- Cabecera: `f"{company} | {doc_type} | FY{doc_period} | {section}"`. Tokens contados con el tokenizer del embedder (función inyectable; en tests, `len(text.split())`).

- [x] Tests: `test_chunks_never_cross_pages`, `test_table_stays_whole_when_small`, `test_huge_table_split_by_rows_repeating_header` (Foco 3: cada trozo empieza con la cabecera y la línea `|---|`), `test_prose_respects_target_and_overlap`, `test_header_has_company_type_period_section`.
- [x] Ver fallar, implementar, ver pasar. Commit `feat: chunk by page with whole tables`.

### Tarea 5: Embeddings, carga e índices, UMAP

**Ficheros:** crear `src/hybrid_rag/models.py`, `src/hybrid_rag/ingest.py`, `tests/test_ingest.py`.

**Interfaces (produce):**
- `models.Embedder` (Protocol): `dim: int`, `embed_documents(texts: list[str]) -> np.ndarray`, `embed_query(text: str) -> np.ndarray` (normalizados).
- `models.Reranker` (Protocol): `score(query: str, texts: list[str]) -> list[float]`.
- `models.QwenEmbedder(device)`, `models.BgeReranker(device)`, `models.FakeEmbedder(dim=1024)` (hash determinista de tokens: textos con palabras comunes quedan cerca), `models.FakeReranker` (solapamiento de palabras). `models.load(kind: str, fake: bool)` según `HRAG_FAKE_MODELS=1`.
- `ingest.load_chunks(conn, docs, chunks, embedder, batch: int = 64) -> int` (borra e inserta por documento; idempotente).
- `ingest.compute_umap(conn, seed: int = 13) -> None`.
- CLI: `hrag ingest` (trocear + embeber + cargar, checkpoint por documento), `hrag umap`.

- [x] **Avisar a David** antes de descargar Qwen3-Embedding-0.6B (~1,2 GB) y bge-reranker-v2-m3 (~2,3 GB), con el total.
- [x] Tests (fake, contra la base de datos): `test_load_is_idempotent`, `test_chunks_inherit_document_sector`, `test_umap_fills_coordinates`.
- [x] Ver fallar, implementar, ver pasar. Ingesta real en segundo plano; anotar tiempo y nº de fragmentos en `PROJECT.md`.
- [x] Commit `feat: embed and index chunks, compute the corpus map`.

### Tarea 6: Recuperación con las cuatro configuraciones

**Ficheros:** crear `src/hybrid_rag/retrieve.py`, `tests/test_retrieve.py`, `tests/fixtures/corpus.py` (≈30 fragmentos sintéticos en 3 sectores, cargados con `FakeEmbedder`).

**Interfaces (produce):**
- `Config = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]`.
- `retrieve.Hit`: `chunk_id, doc_name, page, sector, text, header, scores: dict[str, float]` (`bm25`, `dense`, `rrf`, `rerank` según etapa).
- `retrieve.search(conn, user: str, query: str, config: Config, embedder, reranker | None, k: int = 8) -> list[Hit]`. Ramas con `LIMIT 50` y filtro de sector explícito; RRF k = 60 en una sola sentencia con CTEs; rerank sobre el top 50. Siempre dentro de `db.as_user`.
- `retrieve.escape_query(text: str) -> str`: la pregunta va como término(s) literales a `pg_search`, sin operadores.

- [x] Tests:
  - `test_bm25_finds_exact_term`, `test_dense_finds_paraphrase` (con el fake), `test_hybrid_contains_both_tops`, `test_rerank_reorders_top`.
  - `test_filter_is_inside_the_query_not_after` (usuario con un sector: devuelve `k` resultados de su sector aunque los mejores globales sean de otro).
  - `test_rls_blocks_even_without_filter`: llamar a la consulta interna sin cláusula de sector → sigue sin fugas.
  - `test_user_with_no_sectors_gets_nothing` (Foco 1; usuario de prueba con conjunto vacío inyectado).
  - `test_query_syntax_is_inert` (Foco 4: `'revenue" OR sector:Utilities (-'` no falla ni amplía resultados).
- [x] Ver fallar, implementar, ver pasar. Commit `feat: hybrid retrieval with in-query sector filter`.

### Tarea 7: Respuesta con citas y negativa

**Ficheros:** crear `src/hybrid_rag/answer.py`, `src/hybrid_rag/prompts/answer.md`, `tests/test_answer.py`.

**Interfaces (produce):**
- `answer.Citation`: `n, doc_name, page, snippet`. `answer.Answer`: `text, citations, refused: bool, hits, timings: dict[str, float]`.
- `answer.answer(question: str, hits: list[Hit], llm, threshold: float | None) -> Answer`. Negativa si: no hay hits; el mejor `rerank` < `threshold`; o ninguna cita válida en la salida.
- `answer.parse_citations(text: str, hits) -> tuple[str, list[Citation]]`: descarta `[n]` fuera de rango (Foco 2).
- El prompt exige citar `[n]`, usar solo fragmentos sobre la entidad y el periodo preguntados, y responder exactamente `REFUSAL` si no hay evidencia. LLM vía `agent_eval.llm.client_from_env("AGENT")` (Ollama, `qwen3-8b-8k`, razonamiento apagado).

- [x] Tests (LLM falso): `test_valid_citations_map_to_doc_and_page`, `test_out_of_range_citation_dropped_then_refuses` (Foco 2), `test_low_rerank_score_refuses`, `test_model_refusal_is_normalised`, `test_no_hits_refuses`.
- [x] Ver fallar, implementar, ver pasar. Commit `feat: cited answers with explicit refusal`.

### Tarea 8: Split y casos propios (punto de revisión de David)

**Ficheros:** crear `src/hybrid_rag/evalsets.py`, `cases/project.yaml`, `cases/review-sheet.md` (generada), `tests/test_evalsets.py`.

**Interfaces (produce):**
- `evalsets.split(questions, seed: int = 13, dev_size: int = 30) -> tuple[list, list]` estratificado por `question_type`.
- `evalsets.ProjectCase`: `id, kind: Literal["unanswerable","permission"], user, question, note, source: "project", reviewed: bool = False`.
- `evalsets.load_project_cases(path) -> list[ProjectCase]` (solo cuentan los `reviewed: true`).
- `evalsets.harness_cases(questions, project_cases, split) -> list[dict]`: YAML de casos para el harness (`rubric` = respuesta + justificación de FinanceBench; negativas con `output_contains: [REFUSAL]`; permisos con el usuario en el id).

- [x] Tests: `test_split_is_deterministic_and_stratified` (30/120, proporción por tipo ±1), `test_unreviewed_cases_do_not_count`, `test_permission_case_user_excludes_question_sector`.
- [x] Redactar unos 20 casos `unanswerable` (año no indexado, métrica no publicada, empresa fuera del corpus) y unos 20 `permission` (preguntas de FinanceBench con un usuario sin ese sector), todos `reviewed: false`.
- [x] Generar `cases/review-sheet.md` (una línea por caso con casilla `ok / cambiar / quitar` y hueco para notas) y **pedir a David que la revise**. Mientras tanto se sigue con las tareas 9 y 11. Al volver, aplicar sus notas y marcar `reviewed: true` solo en los que él aprobó.
- [x] Commit `feat: deterministic split and project-authored cases`.

### Tarea 9: Evaluación de recuperación

**Ficheros:** crear `src/hybrid_rag/eval_retrieval.py`, `tests/test_eval_retrieval.py`.

**Interfaces (produce):**
- `eval_retrieval.page_hit(hit, evidence_pages: set[tuple[str,int]]) -> bool`.
- `eval_retrieval.metrics(results) -> dict` con `recall@5`, `recall@10`, `mrr`, contando solo evidencias validadas (tarea 3).
- `eval_retrieval.leaks(results, users) -> list` (fragmento de un sector fuera de la cobertura del usuario; consulta la verdad con una conexión de administrador, no con lo que devolvió la búsqueda).
- `hrag eval-retrieval --split test`: fases con checkpoint en `runs/retrieval-<config>.jsonl` (recuperar → rerank), tabla por configuración, sale con código 1 si hay alguna fuga.

- [x] Tests: `test_recall_and_mrr_on_toy_ranking` (valores exactos: recall@5 = 0,5, MRR = 0,75 en el ejemplo), `test_unvalidated_evidence_is_excluded`, `test_leak_detected_and_exit_code`.
- [x] Ajuste en dev: comparar Qwen3 vs BGE-base solo si la regla del diseño lo pide (≥ 5 puntos de recall@10 o > 2 h); ajustar el umbral de negativa en dev y guardarlo en `config/threshold.json`.
- [x] Ejecutar en test. Esperado: tabla de 4 filas y 0 fugas. Commit `feat: retrieval evaluation with leak gate`.

### Tarea 10: Respuestas con el harness y calibración (punto de etiquetado de David)

**Ficheros:** crear `src/hybrid_rag/harness_adapter.py`, `src/hybrid_rag/numeric.py`, `scripts/benchmark.sh`, `tests/test_harness_adapter.py`, `tests/test_numeric.py`; `pyproject.toml` añade `agent-eval-harness` como dependencia git.

**Interfaces (produce):**
- `harness_adapter.make_agent(config: str = "hybrid_rerank", user: str = "admin") -> Agent` (spec `hybrid_rag.harness_adapter:make_agent?config=bm25&user=analyst_tech`). `run()` devuelve un `Trace` con una llamada `retrieve` (args `{config, user}`, resultado: doc/página/sector de cada fragmento) y una llamada `cite` por cita (`{doc_name, page}`), así funcionan `must_call`, `args_match` y el juez del harness. Reutiliza los checkpoints de la tarea 9 si existen.
- `numeric.figures(text) -> list[Decimal]` y `numeric.matches(reference: str, answer: str) -> bool | None` (normaliza `$`, `,`, `%`, millones/billones, redondeo a la precisión de la referencia; `None` si la referencia no es numérica).
- `scripts/benchmark.sh`: las 4 configuraciones con `--no-judge`, luego `evals judge`, luego `hrag score-numeric` y los informes HTML.

- [x] Tests: `test_trace_exposes_retrieval_and_citations`, `test_refusal_trace_has_no_cite`, `test_numeric_matches_units_and_rounding` (`"$1,577.00 million"` vs `"1.58 billion"` → True; `"12.5%"` vs `"12%"` → False), `test_non_numeric_reference_returns_none`.
- [x] Ver fallar, implementar, ver pasar. Ejecutar `scripts/benchmark.sh` en segundo plano (sin otro uso de GPU a la vez).
- [x] Fidelidad: segunda pasada del juez con la rúbrica "every sentence with a figure cites a chunk that contains it", sobre la configuración ganadora.
- [x] Generar la hoja de etiquetado a ciegas de ~30 respuestas (`evals label`, estratificada por configuración y veredicto) y **pedir a David que la rellene**. Con sus etiquetas, `evals calibrate` → precisión y kappa.
- [x] Commit `feat: answer evaluation through agent-eval-harness`.

### Tarea 11: API, interfaz y mapa

**Ficheros:** crear `src/hybrid_rag/api.py`, `src/hybrid_rag/static/index.html`, `src/hybrid_rag/static/app.js`, `tests/test_api.py`.

**Interfaces (produce):**
- `POST /ask {question, user, config}` → `{answer, refused, citations[], hits[] (con scores por etapa), timings}`; 422 con usuario o config desconocidos.
- `GET /map?user=` → `[{chunk_id, x, y, doc_name, sector}]` solo de los sectores del usuario (también por RLS).
- `GET /` sirve la página: selector de usuario y configuración, respuesta con citas clicables (documento y página), mapa D3 con los fragmentos recuperados resaltados y el resto atenuado.

- [x] Tests (`TestClient`, modelos falsos, LLM falso): `test_ask_returns_citations`, `test_ask_unknown_user_is_422`, `test_map_is_filtered_by_user`.
- [x] Probar la página con `playwright-cli` contra `uv run hrag serve` (servida por http, no `file:`), captura en `docs/map.png`.
- [x] Commit `feat: API and single-page UI with the corpus map`.

### Tarea 12: Latencia, README y cierre

**Ficheros:** crear `scripts/latency.py`, `README.md`; modificar `PROJECT.md`, `../README.md` (tabla del lab).

- [x] `scripts/latency.py`: 30 preguntas de test por configuración, secuencial, embedder y reranker en CPU y modelo en GPU; p50/p95 en `runs/latency.json`.
- [x] README en inglés: diagrama (mermaid), tabla de resultados por configuración (recall@5/10, MRR, corrección del juez, coincidencia numérica, fidelidad, negativas, fugas, p50/p95), calibración del juez con kappa, captura del mapa, decisiones y trade-offs, "What broke and how I fixed it", quickstart (`docker compose up -d db`, `uv run hrag download`, `ingest`, `serve`), créditos y licencia de FinanceBench.
- [x] Revisión final de toda la rama con un revisor nuevo (modelo más capaz); arreglar críticos e importantes con TDD.
- [x] Crear `davidtarrasap/hybrid-rag` (autorizado), push y CI en verde.
- [x] Actualizar `PROJECT.md` (Estado), este plan y la tabla del lab. Commit `docs: publish results`.
