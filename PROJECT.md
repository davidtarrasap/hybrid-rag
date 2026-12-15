# 03 · hybrid-rag

## Qué es

Un **buscador con respuestas citadas** sobre un corpus real y complicado, construido como lo haría una empresa y medido como un experimento.

- **Corpus difícil**: PDFs con tablas, escaneos o normativa extensa (candidatos: BOE, informes 10-K de la SEC o documentación técnica pública).
- **Búsqueda híbrida**: BM25 (palabras clave) + embeddings (semántica), fusionadas con RRF, más un **reranker** (cross-encoder).
- **Permisos por documento**: cada usuario de prueba tiene un rol y solo puede recuperar lo que tiene permitido. El filtro se aplica **en la búsqueda**, no después de generar la respuesta.
- **Citas** a fragmento y página en cada respuesta, y negativa explícita cuando no hay evidencia.
- **Comparativa medida** (con el harness 01): solo-BM25 vs solo-semántica vs híbrida vs híbrida+reranker, en recall@k, MRR, fidelidad a las fuentes, latencia y coste.
- **Toque visual**: un mapa 2D (UMAP) de los embeddings del corpus donde se iluminan los fragmentos recuperados para cada pregunta, comparando métodos.

## Por qué importa

El RAG es lo más pedido en empresa, pero el "chat con tus PDFs" no distingue a nadie. Lo que distingue es manejar documentos feos, permisos y una evaluación honesta que diga qué configuración gana y por qué.

## Alcance

**Sí:** pipeline de ingesta (parseo de PDF y tablas, troceado justificado), índice híbrido, reranker, ACL, API (FastAPI), UI sencilla con el mapa de embeddings, dataset de evaluación con preguntas y respuestas de referencia, y tabla de resultados.

**No:** multi-tenant real, ni sincronización incremental con fuentes vivas.

**Anti-objetivo:** subir números sin un dataset de evaluación construido con cuidado (preguntas de distintos tipos: factuales, multi-documento, sin respuesta).

## Stack propuesto (por confirmar)

Python, FastAPI, Postgres + pgvector (o Qdrant) con BM25, embeddings y reranker open source locales (familias BGE/E5/Qwen3-Embedding), LLM gratuito para generar las respuestas, y frontend ligero (Next.js o HTML + D3/deck.gl) para el mapa.

## Decisiones abiertas

1. Corpus (BOE, SEC u otro). El tamaño de descarga debe quedarse por debajo de 2 GB.
2. Vector store: pgvector (encaja con Supabase y Postgres) o Qdrant.
3. Si la UI va dentro del repo o como página aparte.

## Estado

- 14-12-2026: definido. Va después de 02.
- 15-12-2026: diseño aprobado (`docs/design.md`): FinanceBench (84 documentos SEC, 150 preguntas), permisos por sector con RLS, todo en Postgres con ParadeDB, revisión humana de casos y calibración del juez. Plan en `PLAN.md` (tareas 0–12).
