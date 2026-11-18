#!/bin/bash
# From Spark, after an mll canary job has finished: download its result store and logs,
# then check, measure and upload it exactly as the Spark and API canaries do.
#
# Usage (project root on Spark): scripts/canary/harvest_mll.sh llama-3.1-8b|qwen3.8-27b|gemma-4-31b <slurm-job-id>
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=${1:?usage: $0 <name> <slurm-job-id>}
JOB=${2:?usage: $0 <name> <slurm-job-id>}
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
CONFIG=configs/canary/$NAME.toml
[[ -f $CONFIG ]] || { echo "FATAL: no $CONFIG" >&2; exit 1; }
MAX_MODEL_LEN=32768   # docs/run-settings.md
STORIES=$(cat configs/canary/stories.txt)
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set (thematic-motion embeddings)}"
mkdir -p outputs/canary-v1 logs

raca download mll "$REMOTE/outputs/canary-v1/$NAME.jsonl" "outputs/canary-v1/$NAME.jsonl"
raca download mll "$REMOTE/logs/vllm_mll_$JOB.log" "logs/vllm_mll_$JOB.log"
raca download mll "$REMOTE/logs/vllm_mll_server_$JOB.log" "logs/vllm_mll_server_$JOB.log"
# The job log holds the exact server command; keep just that part for the dataset metadata.
grep -E "^(model=.* revision=|gpu_mem_util=|vllm_env=|server command:)" "logs/vllm_mll_$JOB.log" > "logs/vllm_mll_$JOB.args"
SERVER_ARGS_FILE="logs/vllm_mll_$JOB.args"
if ! grep -q -- "--generation-config vllm" "$SERVER_ARGS_FILE"; then
  echo "FATAL: $SERVER_ARGS_FILE does not show --generation-config vllm (docs/run-settings.md)" >&2; exit 1
fi
grep -E "pipeline command exited with" "logs/vllm_mll_$JOB.log" || echo "WARNING: no pipeline exit line in the job log"

set +e
.venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --max-model-len "$MAX_MODEL_LEN" \
  --report "outputs/canary-v1/check_$NAME.md"
CHECK_STATUS=$?
.venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/canary-v1/measures/$NAME"
MEASURE_STATUS=$?
/home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "outputs/canary-v1/$NAME.jsonl" \
  --dataset "story-writing-feedback-canary-v1-$NAME" --config-file "$CONFIG" \
  --job-id "mll:$JOB" --cluster mll --status partial --canary \
  --extra-file "outputs/canary-v1/check_$NAME.md" \
  --extra-file "outputs/canary-v1/measures/$NAME/per_text.csv" \
  --extra-file "outputs/canary-v1/measures/$NAME/per_condition.csv" --server-args-file "logs/vllm_mll_$JOB.args"
UPLOAD_STATUS=$?
set -e
echo "check exit $CHECK_STATUS, measures exit $MEASURE_STATUS, upload exit $UPLOAD_STATUS"
[[ $CHECK_STATUS -eq 0 && $MEASURE_STATUS -eq 0 && $UPLOAD_STATUS -eq 0 ]]
