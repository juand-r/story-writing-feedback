#!/bin/bash
# Canary v2 for an API author (fixed editor Qwen3.8-27B on mll), on Spark, in two steps:
#   draft  : drafts and notes (reusing the identical canary-v1 records if present), smoke test
#   revise : after the mll edit-api job, fetch the store and that job's log, revise, then check,
#            measure and upload
# Usage (project root on Spark): scripts/canary-v2/run_api.sh gpt|opus draft
#                                scripts/canary-v2/run_api.sh gpt|opus revise <edit-api job id>
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
  gpt)  NAME=gpt-5.5;  : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}" ;;
  opus) NAME=opus-5.5; : "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY is not set}"; : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set (embeddings)}" ;;
  *) echo "usage: $0 gpt|opus draft|revise" >&2; exit 2 ;;
esac
CONFIG=configs/canary-v2/$NAME.toml
STORE=outputs/canary-v2/$NAME.jsonl
STORIES=$(cat configs/canary-v2/stories.txt)
MAX_MODEL_LEN=32768  # the editor (Qwen) is an open model; docs/run-settings.md
mkdir -p logs outputs/canary-v2

case "${2:-}" in
  draft)
    if [[ ! -e $STORE && -s outputs/canary-v1/$NAME.jsonl ]]; then
      .venv/bin/python scripts/copy_records.py --from "outputs/canary-v1/$NAME.jsonl" --to "$STORE" --stages P0,P1
    fi
    .venv/bin/python scripts/smoke_backend.py --config "$CONFIG" | tee "logs/canary2_smoke_$NAME.log"
    .venv/bin/python -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --phases draft 2>&1 \
      | tee "logs/canary2_draft_$NAME.log"
    ;;
  revise)
    JOB=${3:?revise needs the edit-api job id (for the editor server log)}
    scripts/canary-v2/fetch_store.sh "$STORE"
    raca download mll "/datastor2/jdr/Projects/story-writing-feedback/logs/vllm_mll_pair_$JOB.log" "logs/vllm_mll_pair_$JOB.log"
    ARGS_FILE=logs/vllm_mll_pair_$JOB.args
    grep -E "^(vllm_env=|editor model=|author model=|max_model_len=|(editor|author) server command:)" \
      "logs/vllm_mll_pair_$JOB.log" > "$ARGS_FILE"
    grep -q -- "--generation-config vllm" "$ARGS_FILE" || { echo "FATAL: editor server did not run with --generation-config vllm" >&2; exit 1; }
    set +e
    .venv/bin/python -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --phases revise 2>&1 \
      | tee "logs/canary2_revise_$NAME.log"
    PIPELINE_STATUS=${PIPESTATUS[0]}
    .venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --max-model-len "$MAX_MODEL_LEN" \
      --report "outputs/canary-v2/check_$NAME.md"
    CHECK_STATUS=$?
    .venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/canary-v2/measures/$NAME"
    MEASURE_STATUS=$?
    EXTRAS=(--extra-file "outputs/canary-v2/check_$NAME.md")
    (( MEASURE_STATUS != 0 )) || EXTRAS+=(--extra-file "outputs/canary-v2/measures/$NAME/per_text.csv" \
      --extra-file "outputs/canary-v2/measures/$NAME/per_condition.csv")  # never upload stale scores
    /home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "$STORE" \
      --dataset "story-writing-feedback-canary-v2-$NAME" --config-file "$CONFIG" \
      --job-id "spark+mll:$JOB" --cluster "spark (author) + mll (editor)" --status partial --canary \
      --server-args-file "$ARGS_FILE" "${EXTRAS[@]}"
    UPLOAD_STATUS=$?
    set -e
    echo "pipeline exit $PIPELINE_STATUS, check exit $CHECK_STATUS, measures exit $MEASURE_STATUS, upload exit $UPLOAD_STATUS"
    [[ $PIPELINE_STATUS -eq 0 && $CHECK_STATUS -eq 0 && $MEASURE_STATUS -eq 0 && $UPLOAD_STATUS -eq 0 ]]
    ;;
  *) echo "usage: $0 gpt|opus draft|revise" >&2; exit 2 ;;
esac
