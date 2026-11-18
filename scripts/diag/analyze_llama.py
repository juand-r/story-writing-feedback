"""Summarize the Llama-3.1-8B settings diagnosis (qwen_diag_job.sh llama).

Per setting: word-salad drafts (95% Wilson interval), and draft length against the target
(words / target words: the prompt asks for "approximately N words"), overall and per story.

Usage (project root): .venv/bin/python scripts/diag/analyze_llama.py \
    --dir outputs/diag-llama-settings --prompts configs/diag/llama-draft-prompts.jsonl \
    --out outputs/diag-llama-settings/summary.md
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_degeneration import load, wilson  # noqa: E402

LABELS = {"meta-rec": "Meta's recommended: temperature 0.6, top-p 0.9", "t1.2": "temperature 1.2, top-p 0.95"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prompts = {
        json.loads(line)["request_id"]: json.loads(line) for line in args.prompts.read_text().splitlines() if line
    }
    lines = [
        "# Llama-3.1-8B settings diagnosis: summary",
        "",
        "The 5 canary draft prompts, 20 runs each per setting, capped at 8,192 tokens. Canary v1 at",
        "1.2 / 0.95: 5 of 5 drafts word salad, 5,400-8,500 words for 560-1,246-word targets.",
        "Word salad = swf.degeneration.is_degenerate, recomputed from the text: a 200-word stretch",
        "under 15% function words or a 50-word stretch under 11% (the 50-word test and full coverage",
        "of the text's end were added 2026-11-18; the flag stored at generation time used only the first rule).",
        "",
        "| Setting | Word salad (95% CI) | Words / target: median (range) | Hit the 8,192-token cap |",
        "|---|---|---|---|",
    ]
    per_story = defaultdict(dict)
    for cond, label in LABELS.items():
        path = args.dir / f"gen-{cond}.jsonl"
        if not path.exists():
            lines.append(f"| {label} | (no file) | | |")
            continue
        rows = load(path)  # `salad` recomputed by the current word-salad test
        k = sum(r["salad"] for r in rows)
        newly = sum(r["salad"] and not r["salad_stored"] for r in rows)
        label = f"{label} [+{newly} found by the stricter test]" if newly else label
        lo, hi = wilson(k, len(rows))
        ratios = [len(r["text"].split()) / prompts[r["request_id"]]["target_words"] for r in rows]
        capped = sum(r["finish_reason"] == "length" for r in rows)
        lines.append(
            f"| {label} | {k}/{len(rows)} ({lo:.0%}–{hi:.0%}) | {statistics.median(ratios):.2f} "
            f"({min(ratios):.2f}–{max(ratios):.2f}) | {capped}/{len(rows)} |"
        )
        for rid in prompts:
            mine = [r for r in rows if r["request_id"] == rid]
            if mine:
                rs = [len(r["text"].split()) / prompts[rid]["target_words"] for r in mine]
                per_story[rid][cond] = (
                    f"{sum(r['salad'] for r in mine)}/{len(mine)} salad, ratio {statistics.median(rs):.2f}"
                )
    lines += ["", "| Story (target words) | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for rid, cells in per_story.items():
        lines.append(
            f"| {rid.split('|')[0]} ({prompts[rid]['target_words']}) | "
            + " | ".join(cells.get(c, "") for c in LABELS)
            + " |"
        )
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
