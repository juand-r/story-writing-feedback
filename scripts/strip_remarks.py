"""Write cleaned story texts (author remarks removed) next to a run's result stores; never edits them.

For every draft (P0) and revision (R*) in each config's store, writes one line to
<out-dir>/<model>.jsonl with the cleaned text and exactly what was removed (swf.clean.clean_story),
and a review page <out-dir>/<model>_review.md listing every change in full, to be read by hand.
Declined revisions (a short note instead of a story; swf.parse.is_declined_revision) are passed
through unchanged and marked; the measures leave them out anyway.

Usage (project root): .venv/bin/python scripts/strip_remarks.py --configs configs/canary-v4/*.toml \
    --out-dir outputs/canary-v4/clean
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.clean import clean_story  # noqa: E402
from swf.parse import is_declined_revision, word_count  # noqa: E402
from swf.pipeline import STAGE_CONTINUATION, STATUS_OK, load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for config_path in args.configs:
        config = load_config(config_path)
        if not config.store_path.exists():
            print(f"skip {config_path}: no store")
            continue
        records = [json.loads(line) for line in config.store_path.read_text(encoding="utf-8").splitlines() if line]
        drafts = {
            r["story_key"]: r["result"]["text"]
            for r in records
            if r["stage"] == STAGE_CONTINUATION and r["status"] == STATUS_OK
        }
        rows, review = [], [f"# Remark removal review: {config.store_path}", ""]
        for r in records:
            if r["status"] != STATUS_OK or not (r["stage"] == STAGE_CONTINUATION or r["stage"].startswith("R")):
                continue
            text = r["result"]["text"]
            declined = r["stage"].startswith("R") and is_declined_revision(drafts.get(r["story_key"], ""), text)
            cleaned = clean_story(text) if not declined else None
            row = {
                "request_id": r["request_id"],
                "story_key": r["story_key"],
                "stage": r["stage"],
                "declined": declined,
                "changed": bool(cleaned and cleaned.changed),
                "removed_start": cleaned.removed_start if cleaned else [],
                "removed_end": cleaned.removed_end if cleaned else [],
                "original_words": word_count(text),
                "clean_words": word_count(cleaned.text) if cleaned else word_count(text),
                "clean_text": cleaned.text if cleaned else text,
            }
            rows.append(row)
            if row["changed"]:
                review += [f"## {r['request_id']}", ""]
                for part in row["removed_start"]:
                    review += ["REMOVED AT START:", "```", part, "```"]
                review += ["CLEAN TEXT STARTS:", "```", row["clean_text"][:300], "```"]
                for part in row["removed_end"]:
                    review += ["REMOVED AT END:", "```", part, "```"]
                review += ["CLEAN TEXT ENDS:", "```", row["clean_text"][-300:], "```", ""]
        name = config.store_path.stem
        (args.out_dir / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        (args.out_dir / f"{name}_review.md").write_text("\n".join(review) + "\n")
        n_changed, n_declined = sum(x["changed"] for x in rows), sum(x["declined"] for x in rows)
        print(f"{name}: {len(rows)} drafts/revisions, {n_changed} cleaned, {n_declined} declined -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
