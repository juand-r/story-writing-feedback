"""Collect Llama-3.1-8B's canary-v1 draft prompts (P0) for the Llama settings diagnosis.

All five canary-v1 Llama drafts turned into word salad at temperature 1.2 and ran 5,400-8,500
words against 560-1,246-word targets. This writes those five prompts (exactly as sent) so they can
be re-run at Meta's recommended settings and at 1.2 for comparison.

Usage (project root): .venv/bin/python scripts/diag/build_llama_prompts.py \
    --store outputs/canary-v1/llama-3.1-8b.jsonl --out configs/diag/llama-draft-prompts.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swf.checks import DEGENERATE_FUNCTION_WORD_SHARE, min_function_word_share  # noqa: E402

TARGET = re.compile(r"approximately (\d+) words")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")
    rows = []
    for line in args.store.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["stage"] != "P0" or not record.get("result"):
            continue
        request, text = record["result"]["request"], record["result"]["text"]
        targets = TARGET.findall(request["user"])
        if len(targets) != 1:
            raise SystemExit(f"{record['request_id']}: expected one word target in the prompt, found {targets}")
        rows.append(
            {
                "request_id": record["request_id"],
                "stage": "P0",
                "kind": "draft",
                "system": request["system"],
                "user": request["user"],
                "target_words": int(targets[0]),
                "input_has_salad": False,
                "original_text": text,
                "original_words": len(text.split()),
                "original_salad": min_function_word_share(text) < DEGENERATE_FUNCTION_WORD_SHARE,
            }
        )
    if len(rows) != 5:
        raise SystemExit(f"expected 5 drafts, found {len(rows)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    for r in rows:
        print(
            f"{r['request_id']}: target {r['target_words']} words; canary v1 wrote {r['original_words']} "
            f"(salad={r['original_salad']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
