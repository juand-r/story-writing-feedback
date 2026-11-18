#!/bin/bash
# From Spark: copy the committed code to mll (checksummed) and submit one canary-v3 job.
#   llama | gemma : author server + Qwen editor server, all phases
#   qwen          : one Qwen server (author = editor), all phases
#   (v3) gemma reuses its canary-v2 P0/P1/R1 records (copied here, uploaded before the job)
#   edit-api      : Qwen editor server only, edit phase for GPT-5.5 and Opus 5.5 (their stores,
#                   with drafts and notes from scripts/canary-v3/run_api.sh draft, are uploaded first)
# Settings: docs/run-settings.md (--max-model-len 32768, --generation-config vllm, thinking off).
#
# Usage (project root on Spark): scripts/canary-v3/submit_mll.sh llama|qwen|gemma|edit-api [--after <jobid>]
# Afterwards: scripts/canary-v3/harvest_mll.sh <name> <jobid>         (open authors)
#             scripts/canary-v3/run_api.sh <gpt|opus> revise <jobid>  (API authors; the edit-api job id)
set -euo pipefail
cd "$(dirname "$0")/../.."
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
rev() { awk -F'\t' -v m="$1" '$1 == m {r = $2} END {print r}' docs/models.lock; }
EDITOR_MODEL=Qwen/Qwen3.8-27B; EDITOR_TP=2; EDITOR_PARSER=qwen3; EDITOR_REVISION=$(rev "$EDITOR_MODEL")
AUTHOR_ENV=""; AUTHOR_TP=0
case "${1:-}" in
  llama) AUTHOR_ENV="AUTHOR_MODEL=meta-llama/Llama-3.1-8B-Instruct AUTHOR_REVISION=$(rev meta-llama/Llama-3.1-8B-Instruct) AUTHOR_TP=1 AUTHOR_REASONING_PARSER=none"
         AUTHOR_TP=1; JOB_ARGS="configs/canary-v3/llama-3.1-8b.toml draft,edit,revise"; NAME=llama-3.1-8b ;;
  gemma) AUTHOR_ENV="AUTHOR_MODEL=google/gemma-4-31B-it AUTHOR_REVISION=$(rev google/gemma-4-31B-it) AUTHOR_TP=4 AUTHOR_REASONING_PARSER=gemma4"
         AUTHOR_TP=4; JOB_ARGS="configs/canary-v3/gemma-4-31b.toml draft,edit,revise"; NAME=gemma-4-31b ;;
  qwen)  JOB_ARGS="configs/canary-v3/qwen3.8-27b.toml draft,edit,revise"; NAME=qwen3.8-27b ;;
  edit-api) JOB_ARGS="configs/canary-v3/gpt-5.5.toml edit configs/canary-v3/opus-5.5.toml edit"; NAME=edit-api ;;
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

# Refuse a second job on the same store while one is pending or running (two writers would
# corrupt it, or the upload below would overwrite letters the first job wrote).
ACTIVE=$(raca ssh mll "squeue -u jdr -h -n swf-canary3-$NAME -o %i")
[[ -z $ACTIVE ]] || { echo "FATAL: swf-canary3-$NAME is already queued or running (job $ACTIVE)" >&2; exit 1; }
scripts/sync_to_mll.sh
raca ssh mll "mkdir -p $REMOTE/outputs/canary-v3"
# Gemma: reuse its canary-v2 drafts, notes and R1 (Gemma's settings are unchanged in v3).
if [[ $1 == gemma && ! -e outputs/canary-v3/gemma-4-31b.jsonl ]]; then
  .venv/bin/python scripts/copy_records.py --from outputs/canary-v2/gemma-4-31b.jsonl \
    --to outputs/canary-v3/gemma-4-31b.jsonl --stages P0,P1,R1
fi
UPLOAD_STORES=""
[[ $1 == edit-api ]] && UPLOAD_STORES="gpt-5.5 opus-5.5"
[[ $1 == gemma ]] && UPLOAD_STORES="gemma-4-31b"
if [[ -n $UPLOAD_STORES ]]; then
  for m in $UPLOAD_STORES; do
    [[ -s outputs/canary-v3/$m.jsonl ]] || { echo "FATAL: no local outputs/canary-v3/$m.jsonl (API authors: run scripts/canary-v3/run_api.sh <gpt|opus> draft first)" >&2; exit 1; }
    # Keep letters an earlier edit job already wrote on mll: fetch first (keeps the longer copy).
    # An ssh failure must stop the script, not look like "no store on mll".
    ON_MLL=$(raca ssh mll "if test -s $REMOTE/outputs/canary-v3/$m.jsonl; then echo yes; else echo no; fi")
    case "$ON_MLL" in
      yes) scripts/canary-v3/fetch_store.sh "outputs/canary-v3/$m.jsonl" ;;
      no) ;;
      *) echo "FATAL: could not tell whether $m's store exists on mll (got: $ON_MLL)" >&2; exit 1 ;;
    esac
    raca upload mll "outputs/canary-v3/$m.jsonl" "$REMOTE/outputs/canary-v3/$m.jsonl"
    [[ $(md5sum < "outputs/canary-v3/$m.jsonl") == $(raca ssh mll "md5sum < $REMOTE/outputs/canary-v3/$m.jsonl") ]] \
      || { echo "FATAL: $m store differs on mll after upload" >&2; exit 1; }
  done
fi
raca ssh mll "cd $REMOTE && \
  EDITOR_MODEL=$EDITOR_MODEL EDITOR_REVISION=$EDITOR_REVISION EDITOR_TP=$EDITOR_TP EDITOR_REASONING_PARSER=$EDITOR_PARSER \
  $AUTHOR_ENV MAX_MODEL_LEN=32768 GENERATION_CONFIG=vllm VLLM_ENV=$REMOTE/.venv-mll \
  sbatch --job-name=swf-canary3-$NAME --time=04:00:00 --gres=gpu:nvidia-A40:$GPUS $DEPENDENCY \
  scripts/vllm_mll_pair.sbatch bash scripts/canary-v3/mll_job.sh $JOB_ARGS"
