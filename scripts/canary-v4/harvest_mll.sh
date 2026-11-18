#!/bin/bash
# From Spark, after an open-author canary-v4 (revise-only) job on mll: fetch its store and logs, then check,
# measure and upload it.
# Usage (project root on Spark): scripts/canary-v4/harvest_mll.sh llama-3.1-8b|qwen3.8-27b|gemma-4-31b <jobid>
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=${1:?usage: $0 <name> <jobid> [<run>]}; JOB=${2:?usage: $0 <name> <jobid> [<run>]}
RUN=${3:-canary-v4}  # names configs/<run>/ and outputs/<run>/
CONFIG=configs/$RUN/$NAME.toml
[[ -f $CONFIG ]] || { echo "FATAL: no $CONFIG" >&2; exit 1; }
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
MAX_MODEL_LEN=32768
STORIES=$(cat configs/$RUN/stories.txt)
: "${OPENAI_API_KEY:?OPENAI_API_KEY is not set (embeddings)}"
mkdir -p logs outputs/$RUN
scripts/canary-v4/fetch_store.sh "outputs/$RUN/$NAME.jsonl"
raca download mll "$REMOTE/logs/vllm_mll_pair_$JOB.log" "logs/vllm_mll_pair_$JOB.log"
ARGS_FILE=logs/vllm_mll_pair_$JOB.args
grep -E "^(vllm_env=|editor model=|author model=|max_model_len=|(editor|author) server command:)" "logs/vllm_mll_pair_$JOB.log" > "$ARGS_FILE"
grep -q -- "--generation-config vllm" "$ARGS_FILE" || { echo "FATAL: server did not run with --generation-config vllm" >&2; exit 1; }
grep -E "pipeline (command )?exit" "logs/vllm_mll_pair_$JOB.log" || echo "WARNING: no pipeline exit line in the job log"
if [[ $RUN == diag-reminder ]]; then
  NOTE="Reminder test (JD 2026-11-18): canary v4 with the request 'Now write your revised Part Two. Make real revisions; do not return the draft unchanged. ...' repeated at the end of every revision prompt (after the note or letter). Drafts, notes and letters reused from canary v4; every revision is new."
else
case "$NAME" in
  gemma-4-31b) NOTE="Canary v4: Gemma-4-31B as author (1.2 / 0.95). Drafts (P0), notes (P1) and the Qwen letters (E_*) are reused from canary v3; every revision is new, written under the revision prompts of 2026-11-18 (\"Make real revisions...\"). Letters by Qwen3.8-27B at Qwen's recommended thinking-off settings." ;;
  qwen3.8-27b) NOTE="Canary v4: Qwen3.8-27B as author and editor at Qwen's recommended thinking-off settings (0.7 / 0.8 / top-k 20 / presence penalty 1.5). Drafts (P0), notes (P1) and the Qwen letters (E_*) are reused from canary v3; every revision is new, written under the revision prompts of 2026-11-18 (\"Make real revisions...\")." ;;
  llama-3.1-8b) NOTE="Canary v4: Llama-3.1-8B as author at Meta's recommended temperature 0.6 / top-p 0.9 (adopted 2026-11-18). Drafts (P0), notes (P1) and the Qwen letters (E_*) are reused from canary v3; every revision is new, written under the revision prompts of 2026-11-18 (\"Make real revisions...\"). Letters by Qwen3.8-27B at Qwen's recommended settings." ;;
  *) echo "FATAL: no description note for $NAME" >&2; exit 1 ;;
esac
fi
# vLLM logs (and otherwise ignores) request fields it does not know; that would silently drop a setting.
IGNORED_STATUS=0
for side in editor author; do
  if raca download mll "$REMOTE/logs/vllm_mll_pair_${JOB}_$side.log" "logs/vllm_mll_pair_${JOB}_$side.log" 2>/dev/null; then
    if grep -q "were present in the request but ignored" "logs/vllm_mll_pair_${JOB}_$side.log"; then
      grep -m3 "were present in the request but ignored" "logs/vllm_mll_pair_${JOB}_$side.log" >&2
      echo "FATAL: the $side server ignored request fields" >&2; IGNORED_STATUS=1
    fi
  fi
done
set +e
.venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --max-model-len "$MAX_MODEL_LEN" \
  --report "outputs/$RUN/check_$NAME.md"
CHECK_STATUS=$?
.venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/$RUN/measures/$NAME"
MEASURE_STATUS=$?
EXTRAS=(--extra-file "outputs/$RUN/check_$NAME.md")
(( MEASURE_STATUS != 0 )) || EXTRAS+=(--extra-file "outputs/$RUN/measures/$NAME/per_text.csv" \
  --extra-file "outputs/$RUN/measures/$NAME/per_condition.csv")  # never upload stale scores
/home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "outputs/$RUN/$NAME.jsonl" \
  --dataset "story-writing-feedback-$RUN-$NAME" --config-file "$CONFIG" \
  --job-id "mll:$JOB" --cluster mll --status partial --canary --server-args-file "$ARGS_FILE" "${EXTRAS[@]}" \
  --description-note "$NOTE"
UPLOAD_STATUS=$?
set -e
echo "check exit $CHECK_STATUS, measures exit $MEASURE_STATUS, upload exit $UPLOAD_STATUS, ignored-fields $IGNORED_STATUS"
[[ $CHECK_STATUS -eq 0 && $MEASURE_STATUS -eq 0 && $UPLOAD_STATUS -eq 0 && $IGNORED_STATUS -eq 0 ]]
