#!/bin/bash
# Canary on Spark for one open model: start vLLM with the settings in docs/run-settings.md,
# send one smoke request, run the pipeline on the canary stories, stop the server, check the run.
#
# Usage (project root on Spark): scripts/canary/run_spark.sh llama|qwen
set -euo pipefail
cd "$(dirname "$0")/../.."

MAX_MODEL_LEN=32768        # docs/run-settings.md
GENERATION_CONFIG=vllm     # docs/run-settings.md: only temperature/top-p apply, no model-specific top_k
PORT=8000                  # matches base_url in the configs
STORIES=$(cat configs/canary/stories.txt)

case "${1:-}" in
  llama) MODEL=meta-llama/Llama-3.1-8B-Instruct; CONFIG=configs/canary/llama-3.1-8b.toml; PARSER=none ;;
  qwen)  MODEL=Qwen/Qwen3.8-27B;                 CONFIG=configs/canary/qwen3.8-27b.toml;  PARSER=qwen3 ;;
  *) echo "usage: $0 llama|qwen" >&2; exit 2 ;;
esac
NAME=$(basename "$CONFIG" .toml)
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set (needed for the thematic-motion embeddings)}"
mkdir -p logs outputs/canary-v1

scripts/vllm_spark.sh --model "$MODEL" --served-name "$MODEL" --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" --reasoning-parser "$PARSER" --generation-config "$GENERATION_CONFIG"
trap 'echo "stopping vLLM"; docker stop swf-vllm-$PORT >/dev/null' EXIT
SERVER_ARGS_FILE=$(ls -t logs/vllm_spark_*.args | head -1)
if ! grep -q -- "--generation-config vllm" "$SERVER_ARGS_FILE"; then
  echo "FATAL: $SERVER_ARGS_FILE does not show --generation-config vllm (docs/run-settings.md)" >&2; exit 1
fi

echo "=== $(date -Is) smoke test"
.venv/bin/python scripts/smoke_backend.py --config "$CONFIG" | tee "logs/canary_smoke_$NAME.log"

# The pipeline exits non-zero if any job failed or was skipped (e.g. one letter did not parse).
# The check and the upload must still run, so the outputs can be read.
set +e
echo "=== $(date -Is) pipeline on $STORIES"
.venv/bin/python -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" 2>&1 | tee "logs/canary_pipeline_$NAME.log"
PIPELINE_STATUS=${PIPESTATUS[0]}
echo "=== $(date -Is) check"
.venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --max-model-len "$MAX_MODEL_LEN" \
  --report "outputs/canary-v1/check_$NAME.md"
CHECK_STATUS=$?
docker stop "swf-vllm-$PORT" >/dev/null && echo "vLLM stopped"
trap - EXIT
echo "=== $(date -Is) flattening measures (thematic motion calls the OpenAI embedding API)"
.venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/canary-v1/measures/$NAME"
MEASURE_STATUS=$?
echo "=== $(date -Is) upload to HuggingFace (separate process, after the model server work)"
/home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "outputs/canary-v1/$NAME.jsonl" \
  --dataset "story-writing-feedback-canary-v1-$NAME" --config-file "$CONFIG" \
  --job-id "spark:canary-$NAME" --cluster spark --status partial --canary \
  --extra-file "outputs/canary-v1/check_$NAME.md" \
  --extra-file "outputs/canary-v1/measures/$NAME/per_text.csv" \
  --extra-file "outputs/canary-v1/measures/$NAME/per_condition.csv" --server-args-file "$SERVER_ARGS_FILE"
UPLOAD_STATUS=$?
set -e
echo "pipeline exit $PIPELINE_STATUS, check exit $CHECK_STATUS, measures exit $MEASURE_STATUS, upload exit $UPLOAD_STATUS"
[[ $PIPELINE_STATUS -eq 0 && $CHECK_STATUS -eq 0 && $MEASURE_STATUS -eq 0 && $UPLOAD_STATUS -eq 0 ]]
