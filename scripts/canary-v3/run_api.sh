#!/bin/bash
# Canary v3 for an API author (fixed editor Qwen3.8-27B on mll), on Spark, in two steps:
#   draft  : drafts, notes and self-revisions R1 (reusing the identical canary-v2 records: only the
#            editor's settings changed in v3, and P0/P1/R1 do not involve the editor), smoke test
#   revise : after the mll edit-api job, fetch the store and that job's log, revise, then check,
#            measure and upload
# Usage (project root on Spark): scripts/canary-v3/run_api.sh gpt|opus draft
#                                scripts/canary-v3/run_api.sh gpt|opus revise <edit-api job id>
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
  gpt)  NAME=gpt-5.5;  : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}" ;;
  opus) NAME=opus-5.5; : "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY is not set}"; : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set (embeddings)}" ;;
  *) echo "usage: $0 gpt|opus draft|revise" >&2; exit 2 ;;
esac
CONFIG=configs/canary-v3/$NAME.toml
STORE=outputs/canary-v3/$NAME.jsonl
STORIES=$(cat configs/canary-v3/stories.txt)
MAX_MODEL_LEN=32768  # the editor (Qwen) is an open model; docs/run-settings.md
mkdir -p logs outputs/canary-v3

case "${2:-}" in
  draft)
    if [[ ! -e $STORE && -s outputs/canary-v2/$NAME.jsonl ]]; then
      .venv/bin/python scripts/copy_records.py --from "outputs/canary-v2/$NAME.jsonl" --to "$STORE" --stages P0,P1,R1
    fi
    .venv/bin/python scripts/smoke_backend.py --config "$CONFIG" | tee "logs/canary3_smoke_$NAME.log"
    .venv/bin/python -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --phases draft 2>&1 \
      | tee "logs/canary3_draft_$NAME.log"
    ;;
  revise)
    JOB=${3:?revise needs the edit-api job id (for the editor server log)}
    scripts/canary-v3/fetch_store.sh "$STORE"
    raca download mll "/datastor2/jdr/Projects/story-writing-feedback/logs/vllm_mll_pair_$JOB.log" "logs/vllm_mll_pair_$JOB.log"
    ARGS_FILE=logs/vllm_mll_pair_$JOB.args
    grep -E "^(vllm_env=|editor model=|author model=|max_model_len=|(editor|author) server command:)" \
      "logs/vllm_mll_pair_$JOB.log" > "$ARGS_FILE"
    grep -q -- "--generation-config vllm" "$ARGS_FILE" || { echo "FATAL: editor server did not run with --generation-config vllm" >&2; exit 1; }
    # vLLM logs (and otherwise ignores) request fields it does not know; that would silently drop a setting.
    raca download mll "/datastor2/jdr/Projects/story-writing-feedback/logs/vllm_mll_pair_${JOB}_editor.log" "logs/vllm_mll_pair_${JOB}_editor.log"
    if grep -q "were present in the request but ignored" "logs/vllm_mll_pair_${JOB}_editor.log"; then
      grep -m3 "were present in the request but ignored" "logs/vllm_mll_pair_${JOB}_editor.log" >&2
      echo "FATAL: the editor server ignored request fields" >&2; exit 1
    fi
    set +e
    .venv/bin/python -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --phases revise 2>&1 \
      | tee "logs/canary3_revise_$NAME.log"
    PIPELINE_STATUS=${PIPESTATUS[0]}
    .venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --max-model-len "$MAX_MODEL_LEN" \
      --report "outputs/canary-v3/check_$NAME.md"
    CHECK_STATUS=$?
    .venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/canary-v3/measures/$NAME"
    MEASURE_STATUS=$?
    EXTRAS=(--extra-file "outputs/canary-v3/check_$NAME.md")
    (( MEASURE_STATUS != 0 )) || EXTRAS+=(--extra-file "outputs/canary-v3/measures/$NAME/per_text.csv" \
      --extra-file "outputs/canary-v3/measures/$NAME/per_condition.csv")  # never upload stale scores
    /home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "$STORE" \
      --dataset "story-writing-feedback-canary-v3-$NAME" --config-file "$CONFIG" \
      --job-id "spark+mll:$JOB" --cluster "spark (author) + mll (editor)" --status partial --canary \
      --server-args-file "$ARGS_FILE" "${EXTRAS[@]}" \
      --description-note "Canary v3: letters by Qwen3.8-27B at Qwen's recommended thinking-off settings (0.7 / 0.8 / top-k 20 / presence penalty 1.5). Rows P0 and P1 come from canary v1 (Spark) via canary v2, and R1 from canary v2; all letters and letter-based revisions are new."
    UPLOAD_STATUS=$?
    set -e
    echo "pipeline exit $PIPELINE_STATUS, check exit $CHECK_STATUS, measures exit $MEASURE_STATUS, upload exit $UPLOAD_STATUS"
    [[ $PIPELINE_STATUS -eq 0 && $CHECK_STATUS -eq 0 && $MEASURE_STATUS -eq 0 && $UPLOAD_STATUS -eq 0 ]]
    ;;
  *) echo "usage: $0 gpt|opus draft|revise" >&2; exit 2 ;;
esac
