#!/bin/bash
# Runs INSIDE scripts/vllm_mll_pair.sbatch (Qwen3.8-27B editor server only): the Qwen word-salad
# diagnosis (docs/run-settings.md, 2026-11-18). $SWF_EDITOR_BASE_URL is the server.
#   main   : score stored answers; re-run failed prompts at 1.2 (8 at once, as in the canary) and
#            at Qwen's recommended thinking-off settings (with and without presence penalty)
#   serial : re-run at 1.2, one request at a time
#   eager  : re-run at 1.2, 8 at once (server started with --enforce-eager by the submit script)
#   tf58   : score + re-run at 1.2, 8 at once (server from the transformers 5.8.0 environment)
#   probe  : (2026-11-18) the two prompts whose letter began with garbage, 100 runs each at 1.2,
#            first 30 tokens only, every token logged with its probability and hidden tokens shown
#   llama  : (2026-11-18; the server is Llama-3.1-8B, not Qwen) the 5 canary drafts, 20 runs each at
#            1.2 / 0.95 and at Meta's recommended 0.6 / 0.9 (Llama's generation_config.json)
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
  probe)
    IDS="test/example_030|gpt-5.5-2026-04-23|E_craft|editor=Qwen/Qwen3.8-27B,test/example_030|google/gemma-4-31B-it|E_creativity|editor=Qwen/Qwen3.8-27B"
    step $D generate --prompts $P --out $OUT/probe-t1.2-c8.jsonl --condition probe-t1.2-c8 "${T12[@]}" --samples 100 \
      --concurrency 8 --max-tokens 30 --request-ids "$IDS" --logprobs 20 --show-special-tokens ;;
  llama)
    LP=configs/diag/llama-draft-prompts.jsonl
    LOUT=outputs/diag-llama-settings
    L=(--prompts $LP --model meta-llama/Llama-3.1-8B-Instruct --chat-template-kwargs '{}' --kinds draft --samples 20 --concurrency 8 --max-tokens 8192)
    step $D generate "${L[@]}" --out $LOUT/gen-meta-rec.jsonl --condition meta-rec --temperature 0.6 --top-p 0.9
    step $D generate "${L[@]}" --out $LOUT/gen-t1.2.jsonl --condition t1.2 "${T12[@]}" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
exit "$STATUS"
