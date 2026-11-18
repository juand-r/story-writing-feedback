"""Compare two outputs of tokenizer_dump_ids.py (e.g. transformers 5.5.4 vs 5.8.0).

Usage: python scripts/diag/tokenizer_compare.py ids-5.5.4.json ids-5.8.0.json
"""

import json
import sys

a, b = (json.load(open(path)) for path in sys.argv[1:3])
print(a["cls"], a["v"], "vs", b["cls"], b["v"])
for key in ("normalizer", "pre_tokenizer", "decoder"):
    print(key, "SAME" if a[key] == b[key] else f"DIFF\n  {a['v']}: {a[key]}\n  {b['v']}: {b[key]}")
for ra, rb in zip(a["rows"], b["rows"], strict=True):
    prompt = "same" if ra["prompt_ids"] == rb["prompt_ids"] else "DIFF"
    answer = (
        "same" if ra["answer_ids"] == rb["answer_ids"] else f"DIFF ({len(ra['answer_ids'])} vs {len(rb['answer_ids'])})"
    )
    print(f"{ra['id'][:55]:55} prompt {prompt} answer {answer}")
