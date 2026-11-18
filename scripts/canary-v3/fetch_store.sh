#!/bin/bash
# Download a result store from mll and keep whichever copy extends the other. Stores are
# append-only, so one copy must be an exact prefix of the other:
#   local is a prefix of mll  -> take the mll copy (it has new records, e.g. editor letters)
#   mll is a prefix of local  -> keep the local copy (e.g. revisions made here after the fetch)
#   neither                   -> stop: the copies have diverged
# Usage: scripts/canary-v3/fetch_store.sh outputs/canary-v3/<name>.jsonl
set -euo pipefail
cd "$(dirname "$0")/../.."
LOCAL=${1:?usage: $0 <store path>}
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
TMP=$(mktemp --tmpdir swf-fetch.XXXXXX)  # system temp dir: nothing is left in outputs/
raca download mll "$REMOTE/$LOCAL" "$TMP"
is_prefix() { local size; size=$(stat -c%s "$1"); head -c "$size" "$2" | cmp -s - "$1"; }  # is $1 a prefix of $2
if [[ ! -s $LOCAL ]] || is_prefix "$LOCAL" "$TMP"; then
  cp -- "$TMP" "$LOCAL"
  echo "fetched $LOCAL from mll: $(wc -l < "$LOCAL") records"
elif is_prefix "$TMP" "$LOCAL"; then
  echo "kept local $LOCAL ($(wc -l < "$LOCAL") records): the mll copy has nothing new"
else
  echo "FATAL: $LOCAL and the mll copy have diverged (neither is a prefix of the other)" >&2
  exit 1
fi
