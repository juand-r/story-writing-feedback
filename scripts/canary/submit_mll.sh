#!/bin/bash
# From Spark: copy the committed code to mll (checksummed), then submit one open model's canary job.
# Settings from docs/run-settings.md (--max-model-len 32768, --generation-config vllm, thinking off
# via the config). Tensor-parallel sizes from scripts/vllm_mll.sbatch's header.
#
# Usage (project root on Spark): scripts/canary/submit_mll.sh llama|qwen|gemma [--after <jobid>]
# Afterwards: scripts/canary/harvest_mll.sh <name> <jobid>
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
  llama) NAME=llama-3.1-8b; MODEL=meta-llama/Llama-3.1-8B-Instruct; TP=1; PARSER=none ;;
  qwen)  NAME=qwen3.8-27b;  MODEL=Qwen/Qwen3.8-27B;                 TP=2; PARSER=qwen3 ;;
  gemma) NAME=gemma-4-31b;  MODEL=google/gemma-4-31B-it;            TP=4; PARSER=gemma4 ;;
  *) echo "usage: $0 llama|qwen|gemma [--after <jobid>]" >&2; exit 2 ;;
esac
DEPENDENCY=""
if [[ ${2:-} == --after ]]; then DEPENDENCY="--dependency=afterok:${3:?--after needs a job id}"; fi
CONFIG=configs/canary/$NAME.toml
REVISION=$(awk -F'\t' -v m="$MODEL" '$1 == m {r = $2} END {print r}' docs/models.lock)
[[ -n $REVISION ]] || { echo "FATAL: $MODEL not in docs/models.lock" >&2; exit 1; }
grep -q "revision = \"$REVISION\"" "$CONFIG" || { echo "FATAL: $CONFIG revision differs from docs/models.lock" >&2; exit 1; }
scripts/sync_to_mll.sh
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
raca ssh mll "cd $REMOTE && mkdir -p outputs/canary-v1 && \
  MODEL=$MODEL REVISION=$REVISION TP=$TP MAX_MODEL_LEN=32768 REASONING_PARSER=$PARSER GENERATION_CONFIG=vllm \
  VLLM_ENV=$REMOTE/.venv-mll \
  sbatch --job-name=swf-canary-$NAME --time=04:00:00 --gres=gpu:nvidia-A40:$TP $DEPENDENCY \
  scripts/vllm_mll.sbatch bash scripts/canary/mll_job.sh $CONFIG"
