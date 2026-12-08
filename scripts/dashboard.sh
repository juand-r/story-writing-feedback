#!/usr/bin/env bash
# Run the shared dashboard tool (raca/tools/claude-dashboard) with this project's config.
#   scripts/dashboard.sh start | stop | serve | watch
#   scripts/dashboard.sh reply [--attach FILE ...] <<'MSG'
#   text
#   MSG
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$HERE/../../tools/claude-dashboard${PYTHONPATH:+:$PYTHONPATH}"
exec /usr/bin/python3 -m claude_dashboard "$@" -c "$HERE/dashboard.toml"
