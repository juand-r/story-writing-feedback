#!/bin/bash
# Build the review dashboard's data and deploy it to Railway, in one command.
#
# The site's data (dashboard/site/data/) is gitignored and rebuilt from outputs/ each time, then
# shipped inside the Docker image (dashboard/Dockerfile). `railway up --no-gitignore` is what
# makes Railway upload the gitignored data directory.
#
# First deploy (one time): pass --setup. It creates the Railway project and service, generates a
# password, sets BASIC_AUTH_USER / BASIC_AUTH_PASS as Railway variables (never in git), generates
# a public domain, and records the project id in dashboard/railway_project_id (committed; an id is
# not a secret). The password is saved to $CRED_FILE (outside the repo, mode 600).
#
# Usage:
#   bash scripts/deploy_dashboard.sh --setup          # first time only
#   bash scripts/deploy_dashboard.sh                  # every later refresh
# Env: RUNS (default "full-validation full-validation-note canary-v4") selects which runs the site shows.
set -euo pipefail
cd "$(dirname "$0")/.."

RAILWAY=${RAILWAY:-$HOME/.local/npm-global/bin/railway}
PROJECT_NAME=story-writing-feedback-review
SERVICE=review
ENVIRONMENT=production
AUTH_USER=review
PROJECT_ID_FILE=dashboard/railway_project_id
CRED_FILE=${CRED_FILE:-$HOME/.config/story-writing-feedback/review-dashboard-login}
RUNS=${RUNS:-"full-validation full-validation-note canary-v4"}

if [ "${1:-}" = "--setup" ]; then
    if [ -f "$PROJECT_ID_FILE" ]; then
        echo "Already set up (project id in $PROJECT_ID_FILE). Run without --setup." >&2
        exit 1
    fi
    echo "==> creating Railway project $PROJECT_NAME"
    INIT_JSON=$(cd dashboard && "$RAILWAY" init --name "$PROJECT_NAME" --json)
    echo "$INIT_JSON"
    # Fails loudly (KeyError) if the CLI's JSON has no "id"; the project then exists but is unrecorded.
    echo "$INIT_JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])' > "$PROJECT_ID_FILE"
    echo "==> creating service $SERVICE with the login variables"
    PASS=$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')
    mkdir -p "$(dirname "$CRED_FILE")"
    (umask 077; printf 'user=%s\npassword=%s\n' "$AUTH_USER" "$PASS" > "$CRED_FILE")
    (cd dashboard && "$RAILWAY" add --service "$SERVICE" \
        --variables "BASIC_AUTH_USER=$AUTH_USER" --variables "BASIC_AUTH_PASS=$PASS")
fi

PROJECT_ID=$(cat "$PROJECT_ID_FILE")

echo "==> 1/3 building dashboard data for runs: $RUNS"
# shellcheck disable=SC2086  # RUNS is a space-separated list on purpose
.venv/bin/python scripts/build_dashboard_data.py --runs $RUNS
# Flattening scores (Scores tab and story pages), from outputs/<run>/measures/; after the line above,
# which clears dashboard/site/data. LENGTH_CORRECTION (default none) is passed through.
# shellcheck disable=SC2086
.venv/bin/python scripts/build_dashboard_scores.py --runs $RUNS --length-correction "${LENGTH_CORRECTION:-none}"

echo "==> 2/3 deploying to Railway (project $PROJECT_ID, service $SERVICE)"
"$RAILWAY" up dashboard --path-as-root --no-gitignore --detach \
    --project "$PROJECT_ID" --service "$SERVICE" --environment "$ENVIRONMENT" \
    --message "dashboard data: $RUNS ($(git rev-parse --short HEAD))"

if [ "${1:-}" = "--setup" ]; then
    echo "==> generating a public domain"
    (cd dashboard && "$RAILWAY" domain --service "$SERVICE")
fi

echo "==> 3/3 done. The deploy goes live in about 2 minutes."
echo "    URL: (cd dashboard && $RAILWAY domain list --service $SERVICE)"
echo "    login: $CRED_FILE"
echo "    verify: .venv/bin/python scripts/dashboard_smoke.py --url <URL> (user/password from the login file)"
