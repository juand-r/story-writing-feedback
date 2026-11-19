#!/bin/bash
# From Spark: copy the committed code to mll (checksummed) and submit one job of run $RUN.
#   llama | gemma : author server + Qwen editor server, all phases
#   qwen          : one Qwen server (author = editor), all phases
#   edit-api      : Qwen editor server only, edit phase for GPT-5.5 and Opus 5.5 (their stores,
#                   with drafts and notes from scripts/run/run_api.sh draft, are uploaded first)
# Settings: docs/run-settings.md (--max-model-len 32768, --generation-config vllm, thinking off).
#
# Usage (project root on Spark): RUN=<run> [API_AUTHORS="opus-5.5"] scripts/run/submit_mll.sh llama|qwen|gemma|edit-api [--after <jobid>]
# Afterwards: RUN=<run> [STATUS=final] scripts/run/harvest_mll.sh <name> <jobid>   (open authors)
#             RUN=<run> scripts/run/run_api.sh <gpt|opus> revise <jobid>  (API authors; the edit-api job id)
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=${RUN:?set RUN to the run name, e.g. RUN=full-validation (configs/$RUN/, outputs/$RUN/)}
API_AUTHORS=${API_AUTHORS:-gpt-5.5 opus-5.5}  # edit-api: whose letters to write (e.g. API_AUTHORS=opus-5.5)
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
rev() { awk -F'\t' -v m="$1" '$1 == m {r = $2} END {print r}' docs/models.lock; }
EDITOR_MODEL=Qwen/Qwen3.8-27B; EDITOR_TP=2; EDITOR_PARSER=qwen3; EDITOR_REVISION=$(rev "$EDITOR_MODEL")
AUTHOR_ENV=""; AUTHOR_TP=0
case "${1:-}" in
  llama) AUTHOR_ENV="AUTHOR_MODEL=meta-llama/Llama-3.1-8B-Instruct AUTHOR_REVISION=$(rev meta-llama/Llama-3.1-8B-Instruct) AUTHOR_TP=1 AUTHOR_REASONING_PARSER=none"
         AUTHOR_TP=1; JOB_ARGS="configs/$RUN/llama-3.1-8b.toml draft,edit,revise"; NAME=llama-3.1-8b ;;
  gemma) AUTHOR_ENV="AUTHOR_MODEL=google/gemma-4-31B-it AUTHOR_REVISION=$(rev google/gemma-4-31B-it) AUTHOR_TP=4 AUTHOR_REASONING_PARSER=gemma4"
         AUTHOR_TP=4; JOB_ARGS="configs/$RUN/gemma-4-31b.toml draft,edit,revise"; NAME=gemma-4-31b ;;
  qwen)  JOB_ARGS="configs/$RUN/qwen3.8-27b.toml draft,edit,revise"; NAME=qwen3.8-27b ;;
  edit-api) JOB_ARGS=""; for m in $API_AUTHORS; do JOB_ARGS="$JOB_ARGS configs/$RUN/$m.toml edit"; done; NAME=edit-api ;;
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
ACTIVE=$(raca ssh mll "squeue -u jdr -h -n swf-$RUN-$NAME -o %i")
[[ -z $ACTIVE ]] || { echo "FATAL: swf-$RUN-$NAME is already queued or running (job $ACTIVE)" >&2; exit 1; }
scripts/sync_to_mll.sh
raca ssh mll "mkdir -p $REMOTE/outputs/$RUN"
UPLOAD_STORES=""
[[ $1 == edit-api ]] && UPLOAD_STORES="$API_AUTHORS"
# An open author's store prepared on Spark (a "+note" run seeded from the full run with
# scripts/seed_note_store.py, 2026-11-18) is uploaded the same way.
[[ $1 != edit-api && -s outputs/$RUN/$NAME.jsonl ]] && UPLOAD_STORES="$NAME"
if [[ -n $UPLOAD_STORES ]]; then
  for m in $UPLOAD_STORES; do
    [[ -s outputs/$RUN/$m.jsonl ]] || { echo "FATAL: no local outputs/$RUN/$m.jsonl (API authors: run scripts/run/run_api.sh <gpt|opus> draft first)" >&2; exit 1; }
    # Keep letters an earlier edit job already wrote on mll: fetch first (keeps the longer copy).
    # An ssh failure must stop the script, not look like "no store on mll".
    ON_MLL=$(raca ssh mll "if test -s $REMOTE/outputs/$RUN/$m.jsonl; then echo yes; else echo no; fi")
    case "$ON_MLL" in
      yes) scripts/run/fetch_store.sh "outputs/$RUN/$m.jsonl" ;;
      no) ;;
      *) echo "FATAL: could not tell whether $m's store exists on mll (got: $ON_MLL)" >&2; exit 1 ;;
    esac
    raca upload mll "outputs/$RUN/$m.jsonl" "$REMOTE/outputs/$RUN/$m.jsonl"
    [[ $(md5sum < "outputs/$RUN/$m.jsonl") == $(raca ssh mll "md5sum < $REMOTE/outputs/$RUN/$m.jsonl") ]] \
      || { echo "FATAL: $m store differs on mll after upload" >&2; exit 1; }
  done
fi
raca ssh mll "cd $REMOTE && \
  EDITOR_MODEL=$EDITOR_MODEL EDITOR_REVISION=$EDITOR_REVISION EDITOR_TP=$EDITOR_TP EDITOR_REASONING_PARSER=$EDITOR_PARSER \
  $AUTHOR_ENV MAX_MODEL_LEN=32768 GENERATION_CONFIG=vllm VLLM_ENV=$REMOTE/.venv-mll \
  sbatch --job-name=swf-$RUN-$NAME --time=08:00:00 --gres=gpu:nvidia-A40:$GPUS $DEPENDENCY \
  scripts/vllm_mll_pair.sbatch bash scripts/run/mll_job.sh $JOB_ARGS"
