#!/bin/bash
# Download a result store from mll, refusing if the local copy is not an exact prefix of it
# (stores are append-only, so the mll copy must start with every local line).
# Usage: scripts/canary-v2/fetch_store.sh outputs/canary-v2/<name>.jsonl
set -euo pipefail
cd "$(dirname "$0")/../.."
LOCAL=${1:?usage: $0 <store path>}
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
TMP=$(mktemp "${LOCAL}.fetch.XXXX")
raca download mll "$REMOTE/$LOCAL" "$TMP"
if [[ -s $LOCAL ]]; then
  SIZE=$(stat -c%s "$LOCAL")
  head -c "$SIZE" "$TMP" | cmp -s - "$LOCAL" || { echo "FATAL: $LOCAL is not a prefix of the mll copy ($TMP kept)" >&2; exit 1; }
fi
mv "$TMP" "$LOCAL"
echo "fetched $LOCAL: $(wc -l < "$LOCAL") records"
