#!/bin/bash
# From Spark: copy the committed code to mll (checksummed), then submit the Gemma-4 canary job.
# Settings from docs/run-settings.md; the vLLM environment from scripts/setup_mll_env.sbatch.
# After the job: scripts/canary/harvest_mll.sh gemma-4-31b <job-id> (download, check, measure, upload).
# (Superseded by scripts/canary/submit_mll.sh gemma; kept because job 127308 was submitted with it.)
set -euo pipefail
cd "$(dirname "$0")/../.."
scripts/sync_to_mll.sh
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
raca ssh mll "cd $REMOTE && mkdir -p outputs/canary-v1 && \
  MODEL=google/gemma-4-31B-it REVISION=518276fb130dc81caf9a4f772e65e63ef2526493 TP=4 \
  MAX_MODEL_LEN=32768 REASONING_PARSER=gemma4 GENERATION_CONFIG=vllm \
  VLLM_ENV=$REMOTE/.venv-mll \
  sbatch --job-name=swf-canary-gemma --time=04:00:00 --gres=gpu:nvidia-A40:4 \
  scripts/vllm_mll.sbatch bash scripts/canary/gemma_mll_job.sh"
