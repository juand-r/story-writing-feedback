#!/bin/bash
# Runs INSIDE scripts/vllm_mll_pair.sbatch for canary v4: the only server is the AUTHOR model (in the
# sbatch script's "editor" slot, $SWF_EDITOR_BASE_URL); letters already exist, so only the revise
# phase runs. Usage (as the sbatch pipeline command): bash scripts/canary-v4/mll_revise_job.sh <config.toml>
set -euo pipefail
CONFIG=${1:?config}
STORIES=$(cat "$(dirname "$CONFIG")/stories.txt")
PY=$VLLM_ENV/bin/python
echo "=== $(date -Is) $CONFIG: revise phase only, author server $SWF_EDITOR_BASE_URL"
"$PY" scripts/smoke_backend.py --config "$CONFIG" --base-url "$SWF_EDITOR_BASE_URL"
set +e
"$PY" -m swf.pipeline --config "$CONFIG" --story-keys "$STORIES" --phases revise --base-url "$SWF_EDITOR_BASE_URL"
RC=$?
set -e
echo "=== $(date -Is) $CONFIG pipeline exit $RC"
exit "$RC"
