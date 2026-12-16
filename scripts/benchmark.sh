#!/usr/bin/env sh
# Reproduces the published results on one 8 GB GPU, in phases that never share it:
# retrieval (embedder + reranker) -> answers (Ollama) -> judge (Ollama).
# Needs: `docker compose up -d db`, an ingested corpus (`hrag ingest` + `hrag umap`), and the
# Ollama models from agent-eval-harness/scripts/setup_models.sh.
#
# Ollama keeps up to 8 GB of past prompts in RAM, useless here because no question repeats. On a
# machine short of memory, run a second server without it and point the benchmark there:
#   OLLAMA_HOST=127.0.0.1:11435 LLAMA_ARG_CACHE_RAM=0 ollama serve
#   AGENT_BASE_URL=http://127.0.0.1:11435/v1 JUDGE_BASE_URL=$AGENT_BASE_URL sh scripts/benchmark.sh
set -e
export PYTHONUNBUFFERED=1 AGENT_MODEL=${AGENT_MODEL:-qwen3-8b-8k}
SPLIT=${SPLIT:-test}
CONFIGS="bm25 dense hybrid hybrid_rerank"
ADAPTER=hybrid_rag.harness_adapter:make_agent

# Exits non-zero, and stops here, if any user retrieves a chunk outside their sectors.
uv run hrag eval-retrieval --split "$SPLIT"
export HRAG_REPLAY="runs/retrieval-$SPLIT.jsonl"

uv run hrag export-cases --split "$SPLIT"
for config in $CONFIGS; do
  for file in cases/generated/"$SPLIT"-*.yaml; do
    user=$(basename "$file" .yaml | sed "s/^$SPLIT-//")
    run="runs/$SPLIT-$config-$user"
    if [ -f "$run.json" ]; then continue; fi # finished in an earlier run
    uv run evals run --agent "$ADAPTER?config=$config&user=$user" --cases "$file" \
      --repeats 1 --no-judge --name "$SPLIT-$config-$user" --out "$run.partial"
    mv "$run.partial" "$run.json"
  done
done

for config in $CONFIGS; do
  uv run evals judge "runs/$SPLIT-$config-admin.json" --cases "cases/generated/$SPLIT-admin.yaml"
done

# Correctness whichever filing is cited (the first judge pass skips answers that fail the checks).
for config in $CONFIGS; do
  uv run evals judge "runs/$SPLIT-$config-admin.json" --cases "cases/generated/$SPLIT-admin.yaml" \
    --judge-all --out "runs/$SPLIT-$config-admin-judgeall.json"
done
uv run hrag faithfulness "runs/$SPLIT-hybrid_rerank-admin.json" "$HRAG_REPLAY" \
  "runs/$SPLIT-hybrid_rerank-faithfulness.json"
uv run hrag score-sources "runs/$SPLIT-hybrid_rerank-faithfulness.json"
if [ "$SPLIT" = test ]; then uv run python scripts/summary.py; fi

uv run hrag score-numeric runs/"$SPLIT"-*-admin.json
uv run evals report "runs/$SPLIT-hybrid_rerank-admin.json" --baseline "runs/$SPLIT-bm25-admin.json" \
  --out "reports/$SPLIT-rerank-vs-bm25.html"
