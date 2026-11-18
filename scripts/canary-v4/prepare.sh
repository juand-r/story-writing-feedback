#!/bin/bash
# Canary v4: start each author's store from its canary-v3 drafts (P0), notes (P1) and letters (E_*),
# whose prompts and settings are unchanged; every revision is written again under the revision
# prompts of 2026-11-18 (docs/run-settings.md). Refuses to overwrite an existing v4 store.
# Usage (project root, Spark): scripts/canary-v4/prepare.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
for name in gpt-5.5 opus-5.5 qwen3.8-27b gemma-4-31b llama-3.1-8b; do
  .venv/bin/python scripts/copy_records.py --from "outputs/canary-v3/$name.jsonl" --to "outputs/canary-v4/$name.jsonl" \
    --stages P0,P1,E_craft,E_creativity,E_hermeneutic,E_author_note
done
