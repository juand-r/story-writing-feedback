#!/bin/bash
# Copy the committed project code (and the TMAS data) to mll, then check every file arrived intact.
#
# Rule: never edit files on the cluster. Edit here, commit, then run this script.
# Usage (from the project root on Spark): scripts/sync_to_mll.sh
set -euo pipefail
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
cd "$(dirname "$0")/.."

if [ -n "$(git status --porcelain -- swf scripts tests docs configs annotations pyproject.toml requirements.txt)" ]; then
  echo "FATAL: uncommitted changes in code or docs; commit before syncing" >&2
  exit 1
fi

raca ssh mll "mkdir -p $REMOTE/logs"
for path in swf scripts tests docs data configs annotations pyproject.toml requirements.txt initial-brainstorm.txt README.md; do
  raca upload mll "$path" "$REMOTE/"
done

# Compare checksums of every tracked file plus the data files.
files=$( (git ls-files swf scripts tests docs configs annotations pyproject.toml requirements.txt initial-brainstorm.txt README.md; ls data/tmas/*.jsonl) | sort)
local_sums=$(md5sum $files)
remote_sums=$(raca ssh mll "cd $REMOTE && md5sum $(echo $files)")
if ! diff <(echo "$local_sums") <(echo "$remote_sums") > /dev/null; then
  echo "FATAL: files on mll differ from the local copies:" >&2
  diff <(echo "$local_sums") <(echo "$remote_sums") >&2 || true
  exit 1
fi
echo "OK: $(echo "$files" | wc -l) files on mll match $(git rev-parse --short HEAD)"
