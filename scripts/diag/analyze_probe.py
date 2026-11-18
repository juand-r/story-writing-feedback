"""Analyze the first-token probe (qwen_diag_job.sh probe): how do garbage letter starts begin?

For each run (first 30 tokens, every token logged with its raw probability and the model's top 20):
- the first generated token: id, text, probability, rank, and whether it is a hidden control token;
- whether the start is garbage (characters from non-Latin scripts in the 30 tokens, or a first
  token outside the model's top 20);
- every sampled token the model gave less than 1e-4 probability (top-p 0.95 at temperature 1.2
  should essentially never pick such a token when the top choices hold most of the probability).

Usage (project root): .venv/bin/python scripts/diag/analyze_probe.py \
    --probe outputs/diag-qwen-degeneration/probe-t1.2-c8.jsonl --tokenizer-dir <dir with tokenizer.json> \
    --out outputs/diag-qwen-degeneration/probe-summary.md
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

UNLIKELY_P = 1e-4
LATIN_END = 0x024F  # Basic Latin through Latin Extended-B
GENERAL_PUNCTUATION = range(0x2000, 0x2070)  # curly quotes, dashes, ellipsis: normal English prose
MIN_FOREIGN_CHARS = 2


def foreign_chars(text: str) -> int:
    """Characters outside the Latin scripts and general punctuation (CJK, Cyrillic, Arabic, Thai, ...)."""
    return sum(ord(c) > LATIN_END and ord(c) not in GENERAL_PUNCTUATION for c in text)


def is_garbage(text: str, first_rank: int | None) -> bool:
    """A 30-token start of an English letter is garbage if it contains characters from other
    scripts, or if its first token was not even among the model's top 20."""
    return foreign_chars(text) >= MIN_FOREIGN_CHARS or first_rank is None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    special = set(tok.all_special_ids) | {int(i) for i in tok.added_tokens_decoder}
    rows = [json.loads(line) for line in args.probe.read_text(encoding="utf-8").splitlines() if line]

    def show(tid: int) -> str:
        return repr(tok.decode([tid], skip_special_tokens=False))

    lines = [
        "# First-token probe: summary",
        "",
        f"Runs: {len(rows)} (first 30 tokens each, temperature 1.2, top-p 0.95)",
        "",
    ]
    for rid in sorted({r["request_id"] for r in rows}):
        runs = [r for r in rows if r["request_id"] == rid]
        firsts = Counter(r["tokens"][0]["id"] for r in runs)
        garbage = [
            r
            for r in runs
            if is_garbage(
                tok.decode([t["id"] for t in r["tokens"]], skip_special_tokens=False), r["tokens"][0]["rank_in_top"]
            )
        ]
        hidden_first = [r for r in runs if r["tokens"][0]["id"] in special]
        unlikely = [(r, i, t) for r in runs for i, t in enumerate(r["tokens"]) if math.exp(t["logprob"]) < UNLIKELY_P]
        lines += [
            f"## {rid}",
            "",
            f"- runs: {len(runs)}; garbage starts: **{len(garbage)}**; first token is a hidden control token: "
            f"{len(hidden_first)}; sampled tokens with probability < {UNLIKELY_P:g}: {len(unlikely)}",
            "- first tokens chosen (count, probability as the model gave it in the first run where chosen):",
        ]
        for tid, n in firsts.most_common():
            p = next(math.exp(r["tokens"][0]["logprob"]) for r in runs if r["tokens"][0]["id"] == tid)
            lines.append(
                f"  - {show(tid)} (id {tid}{', CONTROL TOKEN' if tid in special else ''}): {n} runs, p={p:.3g}"
            )
        model_top = runs[0]["tokens"][0]["top"][:5]
        lines.append(
            "- the model's top-5 first tokens: " + ", ".join(f"{show(t)} {math.exp(lp):.3g}" for t, lp in model_top)
        )
        for r in garbage + [x for x in hidden_first if x not in garbage]:
            text = tok.decode([t["id"] for t in r["tokens"]], skip_special_tokens=False)
            first3 = ", ".join(
                f"{show(t['id'])} p={math.exp(t['logprob']):.2g} rank={t['rank_in_top'] or '>20'}"
                for t in r["tokens"][:3]
            )
            lines.append(f"- sample {r['sample']}: {text[:100]!r}")
            lines.append(f"  first tokens: {first3}")
        for r, i, t in unlikely[:20]:
            lines.append(
                f"- unlikely pick: sample {r['sample']} position {i}: {show(t['id'])} p={math.exp(t['logprob']):.2g}"
            )
        lines.append("")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
