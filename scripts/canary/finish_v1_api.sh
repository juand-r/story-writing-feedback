#!/bin/bash
# Finish the canary-v1 API runs whose run_api.sh was broken mid-run by an edit: the same
# check / measure / upload commands as scripts/canary/run_api.sh (commit at the time).
cd /home/jdr/raca/private_projects/story-writing-feedback
STORIES=$(cat configs/canary/stories.txt)
for NAME in gpt-5.5 opus-5.5; do
  CONFIG=configs/canary/$NAME.toml
  echo "=== $NAME check"; .venv/bin/python scripts/check_run.py --config "$CONFIG" --story-keys "$STORIES" --report "outputs/canary-v1/check_$NAME.md" | tail -3
  if [[ ! -s outputs/canary-v1/measures/$NAME/per_condition.csv ]]; then
    echo "=== $NAME measures"; .venv/bin/python scripts/measure_run.py --config "$CONFIG" --out-dir "outputs/canary-v1/measures/$NAME" 2>&1 | tail -1
  fi
  echo "=== $NAME upload"
  /home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py --store "outputs/canary-v1/$NAME.jsonl" \
    --dataset "story-writing-feedback-canary-v1-$NAME" --config-file "$CONFIG" \
    --job-id "spark:canary-$NAME" --cluster api --status partial --canary \
    --extra-file "outputs/canary-v1/check_$NAME.md" \
    --extra-file "outputs/canary-v1/measures/$NAME/per_text.csv" \
    --extra-file "outputs/canary-v1/measures/$NAME/per_condition.csv" 2>&1 | grep -E "OK:|uploaded|Error|rror|empty" | tail -5
done
