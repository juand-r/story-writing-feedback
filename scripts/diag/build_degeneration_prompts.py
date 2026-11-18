"""Collect the canary-v2 requests whose answers turned into word salad, for the Qwen diagnosis.

Writes one JSON line per request: the exact messages Qwen received, the stored answer, and
whether the INPUT already contained word salad (e.g. a revision of a degenerate draft). Also
adds a few normal letters as controls for the scoring test.

Usage (project root, Spark):
    .venv/bin/python scripts/diag/build_degeneration_prompts.py \
        --stores outputs/canary-v2/{qwen3.8-27b,gpt-5.5,opus-5.5,gemma-4-31b}.jsonl \
        --out configs/diag/qwen-degeneration-prompts.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swf.checks import DEGENERATE_FUNCTION_WORD_SHARE, min_function_word_share  # noqa: E402

QWEN = "Qwen/Qwen3.8-27B"
N_CONTROLS = 3  # normal Qwen letters, scored as a comparison for the degenerate ones


def qwen_wrote(record: dict) -> bool:
    """True if Qwen produced this answer (as editor, or as the author)."""
    return record["result"]["model"] == QWEN or f"|editor={QWEN}" in record["request_id"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stores", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    degenerate, controls = [], []
    for store in args.stores:
        for line in store.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            result = record.get("result")
            if not result or not result.get("text") or not qwen_wrote(record):
                continue
            request = result["request"]
            row = {
                "request_id": record["request_id"],
                "stage": record["stage"],
                "qwen_role": "editor" if "|editor=" in record["request_id"] else "author",
                "system": request["system"],
                "user": request["user"],
                "original_text": result["text"],
                "original_finish_reason": result["finish_reason"],
                "original_completion_tokens": result["completion_tokens"],
                "original_min_function_word_share": round(min_function_word_share(result["text"]), 4),
                "input_has_salad": min_function_word_share(request["user"]) < DEGENERATE_FUNCTION_WORD_SHARE,
            }
            if row["original_min_function_word_share"] < DEGENERATE_FUNCTION_WORD_SHARE:
                row["kind"] = "degenerate"
                degenerate.append(row)
            elif row["qwen_role"] == "editor" and not row["input_has_salad"]:
                row["kind"] = "control"
                controls.append(row)
    # Controls: the first N normal letters, one per story where possible (deterministic order).
    seen, chosen = set(), []
    for row in controls:
        story = row["request_id"].split("|")[0]
        if story not in seen:
            seen.add(story)
            chosen.append(row)
        if len(chosen) == N_CONTROLS:
            break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        for row in degenerate + chosen:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_salad_input = sum(r["input_has_salad"] for r in degenerate)
    print(
        f"{len(degenerate)} degenerate answers ({n_salad_input} with word salad already in the input), "
        f"{len(chosen)} controls -> {args.out}"
    )
    for row in degenerate + chosen:
        print(f"  {row['kind']:10} salad_in_input={row['input_has_salad']!s:5} {row['request_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
