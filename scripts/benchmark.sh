#!/usr/bin/env sh
# Reproduces the published answer-quality results with agent-eval-harness (local GPU, Ollama).
# Needs: `docker compose up -d db`, an ingested corpus (`hrag ingest` + `hrag umap`), reviewed
# project cases, and the Ollama models from agent-eval-harness/scripts/setup_models.sh.
# The embedder and reranker run on CPU (HRAG_DEVICE=cpu) so the answer model has the GPU; the
# judge runs afterwards so the answer model and the judge never share the 8 GB GPU.
set -e
export PYTHONUNBUFFERED=1 HRAG_DEVICE=${HRAG_DEVICE:-cpu} AGENT_MODEL=${AGENT_MODEL:-qwen3-8b-8k}
SPLIT=${SPLIT:-test}
ADAPTER=hybrid_rag.harness_adapter:make_agent

uv run hrag export-cases --split "$SPLIT"
for config in bm25 dense hybrid hybrid_rerank; do
  for file in cases/generated/"$SPLIT"-*.yaml; do
    user=$(basename "$file" .yaml | sed "s/^$SPLIT-//")
    uv run evals run --agent "$ADAPTER?config=$config&user=$user" --cases "$file" \
      --repeats 1 --no-judge --name "$SPLIT-$config-$user"
  done
done

for config in bm25 dense hybrid hybrid_rerank; do
  uv run evals judge "runs/$SPLIT-$config-admin.json" --cases "cases/generated/$SPLIT-admin.yaml"
done

uv run hrag score-numeric runs/"$SPLIT"-*-admin.json
uv run evals report "runs/$SPLIT-hybrid_rerank-admin.json" --baseline "runs/$SPLIT-bm25-admin.json" \
  --out "reports/$SPLIT-rerank-vs-bm25.html"
