#!/bin/bash
# Runs INSIDE scripts/vllm_mll_pair.sbatch (Qwen3.8-27B editor server only): the Qwen word-salad
# diagnosis (docs/run-settings.md, 2026-11-18). $SWF_EDITOR_BASE_URL is the server.
#   main   : score stored answers; re-run failed prompts at 1.2 (8 at once, as in the canary) and
#            at Qwen's recommended thinking-off settings (with and without presence penalty)
#   serial : re-run at 1.2, one request at a time
#   eager  : re-run at 1.2, 8 at once (server started with --enforce-eager by the submit script)
#   tf58   : score + re-run at 1.2, 8 at once (server from the transformers 5.8.0 environment)
# Usage: bash scripts/diag/qwen_diag_job.sh <mode>
set -euo pipefail
MODE=${1:?mode}
PY=$VLLM_ENV/bin/python
P=configs/diag/qwen-degeneration-prompts.jsonl
OUT=outputs/diag-qwen-degeneration
D="$PY scripts/diag/qwen_degeneration.py"
T12=(--temperature 1.2 --top-p 0.95)
REC=(--temperature 0.7 --top-p 0.8 --top-k 20)
STATUS=0
step() { echo "=== $(date -Is) $*"; "$@" || { echo "=== step failed: $*"; STATUS=1; }; }
case "$MODE" in
  main)
    step $D score --prompts $P --out $OUT/score-default.jsonl --label default
    step $D generate --prompts $P --out $OUT/gen-t1.2-c8.jsonl --condition t1.2-c8 "${T12[@]}" --samples 10 --concurrency 8
    step $D generate --prompts $P --out $OUT/gen-rec-c16.jsonl --condition rec-c16 "${REC[@]}" --samples 10 --concurrency 16
    step $D generate --prompts $P --out $OUT/gen-rec-pp1.5-c16.jsonl --condition rec-pp1.5-c16 "${REC[@]}" --presence-penalty 1.5 --samples 10 --concurrency 16 ;;
  serial)
    step $D generate --prompts $P --out $OUT/gen-t1.2-c1.jsonl --condition t1.2-c1 "${T12[@]}" --samples 5 --concurrency 1 ;;
  eager)
    [[ ${EDITOR_EXTRA_ARGS:-} == *--enforce-eager* ]] || { echo "FATAL: eager mode needs EDITOR_EXTRA_ARGS=--enforce-eager" >&2; exit 1; }
    step $D generate --prompts $P --out $OUT/gen-t1.2-eager-c8.jsonl --condition t1.2-eager-c8 "${T12[@]}" --samples 10 --concurrency 8 ;;
  tf58)
    [[ $VLLM_ENV == *-tf58 ]] || { echo "FATAL: tf58 mode needs VLLM_ENV=.../.venv-mll-tf58" >&2; exit 1; }
    "$PY" -c 'import transformers; assert transformers.__version__ == "5.8.0", transformers.__version__; print("transformers", transformers.__version__)'
    step $D score --prompts $P --out $OUT/score-tf58.jsonl --label tf58
    step $D generate --prompts $P --out $OUT/gen-t1.2-tf58-c8.jsonl --condition t1.2-tf58-c8 "${T12[@]}" --samples 10 --concurrency 8 ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
exit "$STATUS"
