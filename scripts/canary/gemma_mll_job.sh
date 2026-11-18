#!/bin/bash
# Runs INSIDE scripts/vllm_mll.sbatch on an mll compute node, after the vLLM server is healthy.
# The server's address comes from $SWF_VLLM_BASE_URL (port derived from the job id).
set -euo pipefail
CONFIG=configs/canary/gemma-4-31b.toml
STORIES=$(cat configs/canary/stories.txt)
PY=/datastor2/jdr/Projects/story-writing-feedback/.venv-mll/bin/python
echo "=== $(date -Is) smoke test against $SWF_VLLM_BASE_URL"
"$PY" scripts/smoke_backend.py --config "$CONFIG" --base-url "$SWF_VLLM_BASE_URL"
echo "=== $(date -Is) pipeline on $STORIES"
"$PY" -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --base-url "$SWF_VLLM_BASE_URL"
