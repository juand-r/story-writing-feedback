"""Summarize the Qwen word-salad diagnosis (outputs of scripts/diag/qwen_degeneration.py).

Per condition: word-salad rate (with a 95% Wilson interval), split by whether the prompt already
contained word salad; for letters, how many have a parseable LETTER section; answers that open
with planning text ("The user wants ..."). Per scoring run: first-token probability and rank,
and the share of answer tokens outside the model's top 20, for degenerate answers vs controls.

Usage (project root): .venv/bin/python scripts/diag/analyze_degeneration.py \
    --dir outputs/diag-qwen-degeneration --out outputs/diag-qwen-degeneration/summary.md
"""

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swf.degeneration import is_degenerate  # noqa: E402
from swf.parse import LetterParseError, extract_letter  # noqa: E402

PLANNING_START = re.compile(r"^\s*(the user wants|okay, |let me |i need to|thinking process)", re.IGNORECASE)
CONDITION_LABELS = {
    "t1.2-c8": "1.2, top-p 0.95; 8 requests at once (as in the canary)",
    "t1.2-c1": "1.2, top-p 0.95; one request at a time",
    "t1.2-eager-c8": "1.2, top-p 0.95; 8 at once; --enforce-eager (no CUDA graphs / compilation)",
    "t1.2-tf58-c8": "1.2, top-p 0.95; 8 at once; transformers 5.8.0 environment",
    "rec-c16": "Qwen's thinking-off settings: 0.7, top-p 0.8, top-k 20",
    "rec-pp1.5-c16": "same + presence penalty 1.5 (Qwen's full recommendation)",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def load(path: Path) -> list[dict]:
    """Rows with `salad` recomputed by the current test (the stored flag is kept as `salad_stored`)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for r in rows:
        if "salad" in r:  # generation rows (scoring rows have none)
            r["salad_stored"], r["salad"] = r["salad"], is_degenerate(r["text"])
    return rows


def letter_parses(text: str) -> bool:
    try:
        extract_letter(text)
    except LetterParseError:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lines = ["# Qwen3.8-27B word-salad diagnosis: summary", ""]

    lines += [
        "## Re-runs of the 16 failed prompts",
        "",
        "Word salad = swf.degeneration.is_degenerate, recomputed from the text: a 200-word stretch",
        "under 15% function words or a 50-word stretch under 11% (the 50-word test and full coverage",
        "of the text's end were added 2026-11-18; the flag stored at generation time used only the first rule).",
        "'Clean input' = the",
        "prompt itself has no word salad (13 prompts); 'salad in input' = revisions of the degenerate",
        "story-010 draft (3 prompts), where the model is asked to revise garbage.",
        "",
        "| Condition | Clean input: salad / answers (95% CI) | Salad in input | Letters with a LETTER section "
        "| Answers opening with planning text | Hit 4,096-token cap |",
        "|---|---|---|---|---|---|",
    ]
    for cond, label in CONDITION_LABELS.items():
        path = args.dir / f"gen-{cond}.jsonl"
        if not path.exists():
            lines.append(f"| {label} | (no file) | | | | |")
            continue
        rows = load(path)
        clean = [r for r in rows if not r["input_has_salad"]]
        dirty = [r for r in rows if r["input_has_salad"]]
        k = sum(r["salad"] for r in clean)
        lo, hi = wilson(k, len(clean))
        letters = [r for r in rows if "|editor=" in r["request_id"]]
        parsed = sum(letter_parses(r["text"]) for r in letters)
        planning = sum(bool(PLANNING_START.match(r["text"])) for r in rows)
        capped = sum(r["finish_reason"] == "length" for r in rows)
        newly = sum(r["salad"] and not r["salad_stored"] for r in rows)
        label = f"{label} [+{newly} found by the stricter test]" if newly else label
        lines.append(
            f"| {label} | {k}/{len(clean)} = {k / len(clean):.1%} ({lo:.1%}–{hi:.1%}) "
            f"| {sum(r['salad'] for r in dirty)}/{len(dirty)} | {parsed}/{len(letters)} | {planning}/{len(rows)} "
            f"| {capped}/{len(rows)} |"
        )

    lines += ["", "### Per prompt (clean input), salad / answers", ""]
    per = defaultdict(dict)
    for cond in CONDITION_LABELS:
        path = args.dir / f"gen-{cond}.jsonl"
        if not path.exists():
            continue
        counts = defaultdict(lambda: [0, 0])
        for r in load(path):
            if not r["input_has_salad"]:
                counts[r["request_id"]][0] += r["salad"]
                counts[r["request_id"]][1] += 1
        for rid, (k, n) in counts.items():
            per[rid][cond] = f"{k}/{n}"
    lines.append("| Prompt | " + " | ".join(CONDITION_LABELS) + " |")
    lines.append("|---|" + "---|" * len(CONDITION_LABELS))
    for rid, cells in per.items():
        lines.append(f"| {rid} | " + " | ".join(cells.get(c, "") for c in CONDITION_LABELS) + " |")

    for score in sorted(args.dir.glob("score-*.jsonl")):
        lines += [
            "",
            f"## Scoring of the stored canary answers ({score.stem})",
            "",
            "Probabilities are the model's own (temperature 1, before top-p). 'Outside top 20' = share",
            "of answer tokens the model did not rank in its top 20 (top-k 20 could never pick them).",
            "",
            "| Kind | Request | First token | p(first) | Rank | Model's top choice | Outside top 20 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in load(score):
            first = r["tokens"][0]
            outside = sum(t["rank"] > 20 for t in r["tokens"]) / len(r["tokens"])
            lines.append(
                f"| {r['kind']} | {r['request_id']} | {first['token']!r} | {math.exp(first['logprob']):.1e} "
                f"| {first['rank']:,} | {first['top1']!r} | {outside:.1%} |"
            )
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
