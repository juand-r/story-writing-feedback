#!/bin/bash
# Runs INSIDE scripts/vllm_mll_pair.sbatch: smoke-test the editor server (and the author server,
# if the author is an open model), then run the pipeline phases for one config.
# $SWF_EDITOR_BASE_URL: editor server; $SWF_VLLM_BASE_URL: author server ("" if none).
#
# Usage (as the sbatch pipeline command; stories from <config dir>/stories.txt): bash scripts/run/mll_job.sh <config.toml> <phases> [<config> <phases> ...]
set -euo pipefail
PY=/datastor2/jdr/Projects/story-writing-feedback/.venv-mll/bin/python
STATUS=0
while [[ $# -gt 0 ]]; do
  CONFIG=$1; PHASES=$2; shift 2
  STORIES=$(cat "$(dirname "$CONFIG")/stories.txt")
  AUTHOR=$(grep -m1 '^model = ' "$CONFIG" | cut -d'"' -f2)
  EDITOR=$(awk '/^\[editor\]/{e=1} e && /^model = /{print; exit}' "$CONFIG" | cut -d'"' -f2)
  ARGS=(--config "$CONFIG" --story-keys "$STORIES" --phases "$PHASES" --editor-base-url "$SWF_EDITOR_BASE_URL")
  if [[ $AUTHOR == "$EDITOR" ]]; then
    ARGS+=(--base-url "$SWF_EDITOR_BASE_URL")   # the author is the editor model: one server for both
  elif [[ -n $SWF_VLLM_BASE_URL ]]; then
    ARGS+=(--base-url "$SWF_VLLM_BASE_URL")
  fi
  echo "=== $(date -Is) $CONFIG: author=$AUTHOR editor=$EDITOR phases=$PHASES"
  "$PY" scripts/smoke_backend.py --config "$CONFIG" --role editor --base-url "$SWF_EDITOR_BASE_URL"
  if [[ -n $SWF_VLLM_BASE_URL && $AUTHOR != "$EDITOR" ]]; then
    "$PY" scripts/smoke_backend.py --config "$CONFIG" --base-url "$SWF_VLLM_BASE_URL"
  fi
  set +e
  "$PY" -m swf.pipeline "${ARGS[@]}"
  RC=$?
  set -e
  echo "=== $(date -Is) $CONFIG pipeline exit $RC"
  (( RC == 0 )) || STATUS=$RC
done
exit "$STATUS"
