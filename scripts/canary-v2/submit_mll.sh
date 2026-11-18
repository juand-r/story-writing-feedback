#!/bin/bash
# From Spark: copy the committed code to mll (checksummed) and submit one canary-v2 job.
#   llama | gemma : author server + Qwen editor server, all phases
#   qwen          : one Qwen server (author = editor), all phases
#   edit-api      : Qwen editor server only, edit phase for GPT-5.5 and Opus 5.5 (their stores,
#                   with drafts and notes from scripts/canary-v2/run_api.sh draft, are uploaded first)
# Settings: docs/run-settings.md (--max-model-len 32768, --generation-config vllm, thinking off).
#
# Usage (project root on Spark): scripts/canary-v2/submit_mll.sh llama|qwen|gemma|edit-api [--after <jobid>]
# Afterwards: scripts/canary-v2/harvest_mll.sh <name> <jobid>         (open authors)
#             scripts/canary-v2/run_api.sh <gpt|opus> revise <jobid>  (API authors; the edit-api job id)
set -euo pipefail
cd "$(dirname "$0")/../.."
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
rev() { awk -F'\t' -v m="$1" '$1 == m {r = $2} END {print r}' docs/models.lock; }
EDITOR_MODEL=Qwen/Qwen3.8-27B; EDITOR_TP=2; EDITOR_PARSER=qwen3; EDITOR_REVISION=$(rev "$EDITOR_MODEL")
AUTHOR_ENV=""; AUTHOR_TP=0
case "${1:-}" in
  llama) AUTHOR_ENV="AUTHOR_MODEL=meta-llama/Llama-3.1-8B-Instruct AUTHOR_REVISION=$(rev meta-llama/Llama-3.1-8B-Instruct) AUTHOR_TP=1 AUTHOR_REASONING_PARSER=none"
         AUTHOR_TP=1; JOB_ARGS="configs/canary-v2/llama-3.1-8b.toml draft,edit,revise"; NAME=llama-3.1-8b ;;
  gemma) AUTHOR_ENV="AUTHOR_MODEL=google/gemma-4-31B-it AUTHOR_REVISION=$(rev google/gemma-4-31B-it) AUTHOR_TP=4 AUTHOR_REASONING_PARSER=gemma4"
         AUTHOR_TP=4; JOB_ARGS="configs/canary-v2/gemma-4-31b.toml draft,edit,revise"; NAME=gemma-4-31b ;;
  qwen)  JOB_ARGS="configs/canary-v2/qwen3.8-27b.toml draft,edit,revise"; NAME=qwen3.8-27b ;;
  edit-api) JOB_ARGS="configs/canary-v2/gpt-5.5.toml edit configs/canary-v2/opus-5.5.toml edit"; NAME=edit-api ;;
  *) echo "usage: $0 llama|qwen|gemma|edit-api [--after <jobid>]" >&2; exit 2 ;;
esac
DEPENDENCY=""
if [[ ${2:-} == --after ]]; then DEPENDENCY="--dependency=afterok:${3:?--after needs a job id}"; fi
[[ -n $EDITOR_REVISION ]] || { echo "FATAL: no revision for $EDITOR_MODEL in docs/models.lock" >&2; exit 1; }
GPUS=$((AUTHOR_TP + EDITOR_TP))
# Every config's revisions must match docs/models.lock (author's, and the editor's).
for cfg in ${JOB_ARGS}; do
  [[ $cfg == *.toml ]] || continue
  while read -r model revision; do
    [[ $(rev "$model") == "$revision" ]] || { echo "FATAL: $cfg: $model revision $revision differs from docs/models.lock" >&2; exit 1; }
  done < <(awk -F'"' '/^model = /{m=$2} /^revision = /{print m, $2}' "$cfg")
done

scripts/sync_to_mll.sh
raca ssh mll "mkdir -p $REMOTE/outputs/canary-v2"
if [[ $1 == edit-api ]]; then
  for m in gpt-5.5 opus-5.5; do
    [[ -s outputs/canary-v2/$m.jsonl ]] || { echo "FATAL: run scripts/canary-v2/run_api.sh ${m%%-*} draft first" >&2; exit 1; }
    # Keep letters an earlier edit job already wrote on mll: fetch first (keeps the longer copy).
    if raca ssh mll "test -s $REMOTE/outputs/canary-v2/$m.jsonl"; then scripts/canary-v2/fetch_store.sh "outputs/canary-v2/$m.jsonl"; fi
    raca upload mll "outputs/canary-v2/$m.jsonl" "$REMOTE/outputs/canary-v2/$m.jsonl"
    [[ $(md5sum < "outputs/canary-v2/$m.jsonl") == $(raca ssh mll "md5sum < $REMOTE/outputs/canary-v2/$m.jsonl") ]] \
      || { echo "FATAL: $m store differs on mll after upload" >&2; exit 1; }
  done
fi
raca ssh mll "cd $REMOTE && \
  EDITOR_MODEL=$EDITOR_MODEL EDITOR_REVISION=$EDITOR_REVISION EDITOR_TP=$EDITOR_TP EDITOR_REASONING_PARSER=$EDITOR_PARSER \
  $AUTHOR_ENV MAX_MODEL_LEN=32768 GENERATION_CONFIG=vllm VLLM_ENV=$REMOTE/.venv-mll \
  sbatch --job-name=swf-canary2-$NAME --time=04:00:00 --gres=gpu:nvidia-A40:$GPUS $DEPENDENCY \
  scripts/vllm_mll_pair.sbatch bash scripts/canary-v2/mll_job.sh $JOB_ARGS"
