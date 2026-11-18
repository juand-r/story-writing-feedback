#!/bin/bash
# Canary for one API model: one smoke request, the pipeline on the canary stories, then the check.
#
# Usage (project root on Spark): scripts/canary/run_api.sh gpt|gpt-length|opus
set -euo pipefail
cd "$(dirname "$0")/../.."
STORIES=$(cat configs/canary/stories.txt)
case "${1:-}" in
  gpt)  CONFIG=configs/canary/gpt-5.5.toml ;;
  gpt-length) CONFIG=configs/canary/gpt-5.5-length.toml ;;  # P0 length sentence (JD 2026-11-17)
  opus) CONFIG=configs/canary/opus-5.5.toml ;;
  *) echo "usage: $0 gpt|gpt-length|opus" >&2; exit 2 ;;
esac
NAME=$(basename "$CONFIG" .toml)
mkdir -p logs outputs/canary-v1
case "$1" in  # the keys come from the shell environment (set in ~/.bashrc)
  gpt|gpt-length) : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}" ;;
  opus) : "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY is not set}"; : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set (thematic-motion embeddings)}" ;;
esac

echo "=== $(date -Is) smoke test"
.venv/bin/python scripts/smoke_backend.py --config "$CONFIG" | tee "logs/canary_smoke_$NAME.log"
# The pipeline exits non-zero if any job failed or was skipped (e.g. one letter did not parse).
# The check and the upload must still run, so the outputs can be read.
set +e
echo "=== $(date -Is) pipeline on $STORIES"
.venv/bin/python -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" 2>&1 | tee "logs/canary_pipeline_$NAME.log"
PIPELINE_STATUS=${PIPESTATUS[0]}
echo "=== $(date -Is) check"
.venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --report "outputs/canary-v1/check_$NAME.md"
CHECK_STATUS=$?
echo "=== $(date -Is) flattening measures (thematic motion calls the OpenAI embedding API)"
.venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/canary-v1/measures/$NAME"
MEASURE_STATUS=$?
echo "=== $(date -Is) upload to HuggingFace (separate process, after the model server work)"
/home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "outputs/canary-v1/$NAME.jsonl" \
  --dataset "story-writing-feedback-canary-v1-$NAME" --config-file "$CONFIG" \
  --job-id "spark:canary-$NAME" --cluster api --status partial --canary \
  --extra-file "outputs/canary-v1/check_$NAME.md" \
  --extra-file "outputs/canary-v1/measures/$NAME/per_text.csv" \
  --extra-file "outputs/canary-v1/measures/$NAME/per_condition.csv"
UPLOAD_STATUS=$?
set -e
echo "pipeline exit $PIPELINE_STATUS, check exit $CHECK_STATUS, measures exit $MEASURE_STATUS, upload exit $UPLOAD_STATUS"
[[ $PIPELINE_STATUS -eq 0 && $CHECK_STATUS -eq 0 && $MEASURE_STATUS -eq 0 && $UPLOAD_STATUS -eq 0 ]]
