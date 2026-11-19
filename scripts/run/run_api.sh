#!/bin/bash
# One run ($RUN) for an API author (fixed editor Qwen3.8-27B on mll), on Spark, in two steps:
#   draft  : drafts and notes, smoke test
#   revise : after the mll edit-api job, fetch the store and that job's log, revise, then check,
#            measure and upload
# Usage (project root on Spark): RUN=<run> scripts/run/run_api.sh gpt|opus draft
#                                scripts/run/run_api.sh gpt|opus revise <edit-api job id>
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=${RUN:?set RUN to the run name, e.g. RUN=full-validation (configs/$RUN/, outputs/$RUN/)}
case "${1:-}" in
  gpt)  NAME=gpt-5.5;  : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}" ;;
  opus) NAME=opus-5.5; : "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY is not set}"; : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set (embeddings)}" ;;
  *) echo "usage: $0 gpt|opus draft|revise" >&2; exit 2 ;;
esac
CONFIG=configs/$RUN/$NAME.toml
STORE=outputs/$RUN/$NAME.jsonl
STORIES=$(cat configs/$RUN/stories.txt)
MAX_MODEL_LEN=32768  # the editor (Qwen) is an open model; docs/run-settings.md
mkdir -p logs outputs/$RUN

case "${2:-}" in
  draft)
    .venv/bin/python scripts/smoke_backend.py --config "$CONFIG" | tee "logs/${RUN}_smoke_$NAME.log"
    .venv/bin/python -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --phases draft 2>&1 \
      | tee "logs/${RUN}_draft_$NAME.log"
    ;;
  revise)
    JOB=${3:?revise needs the edit-api job id (for the editor server log)}
    # Only after the letters job has finished cleanly: revising while it still writes would make the
    # local and mll stores diverge.
    STATE=$(raca ssh mll "sacct -j $JOB -X -n -o State" | tr -d ' ')
    [[ $STATE == COMPLETED ]] || { echo "FATAL: edit-api job $JOB is $STATE, not COMPLETED" >&2; exit 1; }
    scripts/run/fetch_store.sh "$STORE"
    raca download mll "/datastor2/jdr/Projects/story-writing-feedback/logs/vllm_mll_pair_$JOB.log" "logs/vllm_mll_pair_$JOB.log"
    ARGS_FILE=logs/vllm_mll_pair_$JOB.args
    grep -E "^(vllm_env=|editor model=|author model=|max_model_len=|(editor|author) server command:)" \
      "logs/vllm_mll_pair_$JOB.log" > "$ARGS_FILE"
    grep -q -- "--generation-config vllm" "$ARGS_FILE" || { echo "FATAL: editor server did not run with --generation-config vllm" >&2; exit 1; }
    grep -q "pipeline command exited with 0" "logs/vllm_mll_pair_$JOB.log" || { echo "FATAL: edit-api job $JOB did not exit 0" >&2; exit 1; }
    # vLLM logs (and otherwise ignores) request fields it does not know; that would silently drop a setting.
    raca download mll "/datastor2/jdr/Projects/story-writing-feedback/logs/vllm_mll_pair_${JOB}_editor.log" "logs/vllm_mll_pair_${JOB}_editor.log"
    if grep -q "were present in the request but ignored" "logs/vllm_mll_pair_${JOB}_editor.log"; then
      grep -m3 "were present in the request but ignored" "logs/vllm_mll_pair_${JOB}_editor.log" >&2
      echo "FATAL: the editor server ignored request fields" >&2; exit 1
    fi
    NOTE="Run $RUN: author $NAME (API defaults, medium effort); letters by Qwen3.8-27B at Qwen's recommended thinking-off settings; revision prompts as adopted 2026-11-18 (end-of-prompt reminder)."
    [[ $RUN == *-note ]] && NOTE="$NOTE Condition +note: the craft, creativity and meaning editors also saw the author's note. 312 of the 780 rows per author (P0, P1, R1, E_author_note, R5, R5x, with every try) are copied unchanged from the full-validation run (same drafts); only the +note stages are new."
    set +e
    .venv/bin/python -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --phases revise 2>&1 \
      | tee "logs/${RUN}_revise_$NAME.log"
    PIPELINE_STATUS=${PIPESTATUS[0]}
    .venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --max-model-len "$MAX_MODEL_LEN" \
      --report "outputs/$RUN/check_$NAME.md"
    CHECK_STATUS=$?
    .venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/$RUN/measures/$NAME"
    MEASURE_STATUS=$?
    EXTRAS=(--extra-file "outputs/$RUN/check_$NAME.md")
    (( MEASURE_STATUS != 0 )) || EXTRAS+=(--extra-file "outputs/$RUN/measures/$NAME/per_text.csv" \
      --extra-file "outputs/$RUN/measures/$NAME/per_condition.csv")  # never upload stale scores
    /home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "$STORE" \
      --dataset "story-writing-feedback-$RUN-$NAME" --config-file "$CONFIG" \
      --job-id "spark+mll:$JOB" --cluster "spark (author) + mll (editor)" --status "${STATUS:-partial}" \
      --server-args-file "$ARGS_FILE" "${EXTRAS[@]}" \
      --description-note "$NOTE"
    UPLOAD_STATUS=$?
    set -e
    echo "pipeline exit $PIPELINE_STATUS, check exit $CHECK_STATUS, measures exit $MEASURE_STATUS, upload exit $UPLOAD_STATUS"
    [[ $PIPELINE_STATUS -eq 0 && $CHECK_STATUS -eq 0 && $MEASURE_STATUS -eq 0 && $UPLOAD_STATUS -eq 0 ]]
    ;;
  *) echo "usage: $0 gpt|opus draft|revise" >&2; exit 2 ;;
esac
