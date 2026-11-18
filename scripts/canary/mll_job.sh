#!/bin/bash
# Runs INSIDE scripts/vllm_mll.sbatch on an mll compute node, after the vLLM server is healthy:
# one smoke request, then the pipeline on the canary stories. The server's address comes from
# $SWF_VLLM_BASE_URL (port derived from the job id).
#
# Usage (as the sbatch pipeline command): bash scripts/canary/mll_job.sh configs/canary/<model>.toml
set -euo pipefail
CONFIG=${1:?usage: $0 <config.toml>}
STORIES=$(cat configs/canary/stories.txt)
PY=/datastor2/jdr/Projects/story-writing-feedback/.venv-mll/bin/python
echo "=== $(date -Is) smoke test against $SWF_VLLM_BASE_URL ($CONFIG)"
"$PY" scripts/smoke_backend.py --config "$CONFIG" --base-url "$SWF_VLLM_BASE_URL"
echo "=== $(date -Is) pipeline on $STORIES"
"$PY" -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --base-url "$SWF_VLLM_BASE_URL"
