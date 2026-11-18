#!/bin/bash
# From Spark: upload one open author's canary-v4 store (from prepare.sh) and submit its revise-only job.
# The job starts only the author's vLLM server (same settings as canary v3: --max-model-len 32768,
# --generation-config vllm). Usage (project root): scripts/canary-v4/submit_mll.sh qwen|gemma|llama [<run>]
# <run> (default canary-v4) names configs/<run>/ and outputs/<run>/, e.g. diag-reminder.
set -euo pipefail
cd "$(dirname "$0")/../.."
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
rev() { awk -F'\t' -v m="$1" '$1 == m {r = $2} END {print r}' docs/models.lock; }
case "${1:-}" in
  qwen)  NAME=qwen3.8-27b;  MODEL=Qwen/Qwen3.8-27B; TP=2; PARSER=qwen3 ;;
  gemma) NAME=gemma-4-31b;  MODEL=google/gemma-4-31B-it; TP=4; PARSER=gemma4 ;;
  llama) NAME=llama-3.1-8b; MODEL=meta-llama/Llama-3.1-8B-Instruct; TP=1; PARSER=none ;;
  *) echo "usage: $0 qwen|gemma|llama" >&2; exit 2 ;;
esac
RUN=${2:-canary-v4}
CONFIG=configs/$RUN/$NAME.toml
STORE=outputs/$RUN/$NAME.jsonl
[[ -f $CONFIG ]] || { echo "FATAL: no $CONFIG" >&2; exit 1; }
grep -q "store_path = \"$STORE\"" "$CONFIG" || { echo "FATAL: $CONFIG does not write $STORE" >&2; exit 1; }
REVISION=$(rev "$MODEL"); [[ -n $REVISION ]] || { echo "FATAL: no revision for $MODEL in docs/models.lock" >&2; exit 1; }
grep -q "revision = \"$REVISION\"" "$CONFIG" || { echo "FATAL: $CONFIG revision differs from docs/models.lock" >&2; exit 1; }
[[ -s $STORE ]] || { echo "FATAL: no $STORE; run scripts/canary-v4/prepare.sh first" >&2; exit 1; }
JOB_NAME=swf-${RUN/canary-v/canary}-$NAME
ACTIVE=$(raca ssh mll "squeue -u jdr -h -n $JOB_NAME -o %i")
[[ -z $ACTIVE ]] || { echo "FATAL: $JOB_NAME is already queued or running (job $ACTIVE)" >&2; exit 1; }
scripts/sync_to_mll.sh
raca ssh mll "mkdir -p $REMOTE/outputs/$RUN"
ON_MLL=$(raca ssh mll "if test -s $REMOTE/$STORE; then echo yes; else echo no; fi")
case "$ON_MLL" in
  yes) scripts/canary-v4/fetch_store.sh "$STORE" ;;  # (fetch_store takes any store path)  # keep revisions an earlier job wrote
  no) ;;
  *) echo "FATAL: could not tell whether $STORE exists on mll (got: $ON_MLL)" >&2; exit 1 ;;
esac
raca upload mll "$STORE" "$REMOTE/$STORE"
[[ $(md5sum < "$STORE") == $(raca ssh mll "md5sum < $REMOTE/$STORE") ]] || { echo "FATAL: $STORE differs on mll after upload" >&2; exit 1; }
raca ssh mll "cd $REMOTE && \
  EDITOR_MODEL=$MODEL EDITOR_REVISION=$REVISION EDITOR_TP=$TP EDITOR_REASONING_PARSER=$PARSER \
  MAX_MODEL_LEN=32768 GENERATION_CONFIG=vllm VLLM_ENV=$REMOTE/.venv-mll \
  sbatch --job-name=$JOB_NAME --time=04:00:00 --gres=gpu:nvidia-A40:$TP \
  scripts/vllm_mll_pair.sbatch bash scripts/canary-v4/mll_revise_job.sh $CONFIG"
