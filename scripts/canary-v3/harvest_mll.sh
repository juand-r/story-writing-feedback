#!/bin/bash
# From Spark, after an open-author canary-v3 job on mll: fetch its store and logs, then check,
# measure and upload it.
# Usage (project root on Spark): scripts/canary-v3/harvest_mll.sh llama-3.1-8b|qwen3.8-27b|gemma-4-31b <jobid>
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=${1:?usage: $0 <name> <jobid>}; JOB=${2:?usage: $0 <name> <jobid>}
CONFIG=configs/canary-v3/$NAME.toml
[[ -f $CONFIG ]] || { echo "FATAL: no $CONFIG" >&2; exit 1; }
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
MAX_MODEL_LEN=32768
STORIES=$(cat configs/canary-v3/stories.txt)
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set (embeddings)}"
mkdir -p logs outputs/canary-v3
scripts/canary-v3/fetch_store.sh "outputs/canary-v3/$NAME.jsonl"
raca download mll "$REMOTE/logs/vllm_mll_pair_$JOB.log" "logs/vllm_mll_pair_$JOB.log"
ARGS_FILE=logs/vllm_mll_pair_$JOB.args
grep -E "^(vllm_env=|editor model=|author model=|max_model_len=|(editor|author) server command:)" "logs/vllm_mll_pair_$JOB.log" > "$ARGS_FILE"
grep -q -- "--generation-config vllm" "$ARGS_FILE" || { echo "FATAL: server did not run with --generation-config vllm" >&2; exit 1; }
grep -E "pipeline (command )?exit" "logs/vllm_mll_pair_$JOB.log" || echo "WARNING: no pipeline exit line in the job log"
set +e
.venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --max-model-len "$MAX_MODEL_LEN" \
  --report "outputs/canary-v3/check_$NAME.md"
CHECK_STATUS=$?
.venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/canary-v3/measures/$NAME"
MEASURE_STATUS=$?
EXTRAS=(--extra-file "outputs/canary-v3/check_$NAME.md")
(( MEASURE_STATUS != 0 )) || EXTRAS+=(--extra-file "outputs/canary-v3/measures/$NAME/per_text.csv" \
  --extra-file "outputs/canary-v3/measures/$NAME/per_condition.csv")  # never upload stale scores
/home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "outputs/canary-v3/$NAME.jsonl" \
  --dataset "story-writing-feedback-canary-v3-$NAME" --config-file "$CONFIG" \
  --job-id "mll:$JOB" --cluster mll --status partial --canary --server-args-file "$ARGS_FILE" "${EXTRAS[@]}"
UPLOAD_STATUS=$?
set -e
echo "check exit $CHECK_STATUS, measures exit $MEASURE_STATUS, upload exit $UPLOAD_STATUS"
[[ $CHECK_STATUS -eq 0 && $MEASURE_STATUS -eq 0 && $UPLOAD_STATUS -eq 0 ]]
