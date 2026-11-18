#!/bin/bash
# Canary v4 for an API author, on Spark: write every revision again under the 2026-11-18 revision
# prompts (drafts, notes and Qwen letters come from canary v3 via prepare.sh), then check, measure
# and upload. The letters' editor server is canary-v3 job 127886 (its args file is stored).
# Usage (project root, Spark):
#   /home/jdr/raca/.tools-venv/bin/python scripts/with_api_keys.py scripts/canary-v4/run_api.sh gpt|opus
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
  gpt)  NAME=gpt-5.5;  : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}" ;;
  opus) NAME=opus-5.5; : "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY is not set}"; : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set (embeddings)}" ;;
  *) echo "usage: $0 gpt|opus" >&2; exit 2 ;;
esac
CONFIG=configs/canary-v4/$NAME.toml
STORE=outputs/canary-v4/$NAME.jsonl
STORIES=$(cat configs/canary-v4/stories.txt)
MAX_MODEL_LEN=32768  # the letters' editor (Qwen) is an open model
LETTERS_JOB=127886
ARGS_FILE=logs/vllm_mll_pair_$LETTERS_JOB.args
[[ -s $STORE ]] || { echo "FATAL: no $STORE; run scripts/canary-v4/prepare.sh first" >&2; exit 1; }
[[ -s $ARGS_FILE ]] || { echo "FATAL: no $ARGS_FILE (written by scripts/canary-v3/run_api.sh revise)" >&2; exit 1; }
.venv/bin/python scripts/smoke_backend.py --config "$CONFIG" | tee "logs/canary4_smoke_$NAME.log"
set +e
.venv/bin/python -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --phases revise 2>&1 | tee "logs/canary4_revise_$NAME.log"
PIPELINE_STATUS=${PIPESTATUS[0]}
.venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --max-model-len "$MAX_MODEL_LEN" \
  --report "outputs/canary-v4/check_$NAME.md"
CHECK_STATUS=$?
.venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/canary-v4/measures/$NAME"
MEASURE_STATUS=$?
EXTRAS=(--extra-file "outputs/canary-v4/check_$NAME.md")
(( MEASURE_STATUS != 0 )) || EXTRAS+=(--extra-file "outputs/canary-v4/measures/$NAME/per_text.csv" \
  --extra-file "outputs/canary-v4/measures/$NAME/per_condition.csv")  # never upload stale scores
/home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "$STORE" \
  --dataset "story-writing-feedback-canary-v4-$NAME" --config-file "$CONFIG" \
  --job-id "spark (revisions); letters mll:$LETTERS_JOB" --cluster "spark (author) + mll (editor, canary v3)" \
  --status partial --canary --server-args-file "$ARGS_FILE" "${EXTRAS[@]}" \
  --description-note "Canary v4: drafts (P0), notes (P1) and the Qwen letters (E_*) are reused from canary v3; every revision is new, written under the revision prompts of 2026-11-18 (\"Make real revisions...\"). Letters by Qwen3.8-27B at Qwen's recommended thinking-off settings."
UPLOAD_STATUS=$?
set -e
echo "pipeline exit $PIPELINE_STATUS, check exit $CHECK_STATUS, measures exit $MEASURE_STATUS, upload exit $UPLOAD_STATUS"
[[ $PIPELINE_STATUS -eq 0 && $CHECK_STATUS -eq 0 && $MEASURE_STATUS -eq 0 && $UPLOAD_STATUS -eq 0 ]]
