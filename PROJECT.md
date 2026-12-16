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

## Stack

Python, FastAPI, Postgres con ParadeDB (BM25 y pgvector), Qwen3-Embedding-0.6B, bge-reranker-v2-m3, qwen3-8b en Ollama y una página con D3 para el mapa.

## Decisiones tomadas

1. Corpus: informes de la SEC con las preguntas de FinanceBench.
2. Todo en Postgres con ParadeDB.
3. La UI va dentro del repo, servida por la propia API.

## Estado

- 14-12-2026: definido. Va después de 02.
- 15-12-2026: diseño aprobado (`docs/design.md`): FinanceBench (84 documentos SEC, 150 preguntas), permisos por sector con RLS, todo en Postgres con ParadeDB, revisión humana de casos y calibración del juez. Plan en `PLAN.md` (tareas 0–12).
- 16-12-2026: benchmark de test cerrado. Gana híbrida + reranker: recall@10 76%, 38% de respuestas correctas con la cita anotada (42% con cualquier cita), 0 fugas, 4,8 s de mediana. Ventaja sobre dense no concluyente (p = 0,14). Juez calibrado con 32 etiquetas a ciegas de David: 78%, kappa 0,56. Revisión final y de seguridad hechas y corregidas.
- 16-12-2026: publicado en https://github.com/davidtarrasap/hybrid-rag con CI en verde. Falta publicar la entrada del portfolio (cuando cierre el 04).
