"""How often revisions copy the draft, per author and condition, across canary runs.

Similarity = swf.checks.similarity (word-level difflib ratio; 1.0 = same words in the same order).
Usage (project root): .venv/bin/python scripts/compare_copy_rates.py outputs/canary-v3 outputs/canary-v4
    --craft-creativity-meaning-only: count only R2–R4 and R2x–R4x (with or without +note), the stages
    that differ between the no-note and +note runs (R1, R5 and R5x are the same texts in both).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.checks import similarity  # noqa: E402
from swf.pipeline import SEES_NOTE_SUFFIX  # noqa: E402

AUTHORS = ["qwen3.8-27b", "gemma-4-31b", "opus-5.5", "llama-3.1-8b", "gpt-5.5"]
NEAR_COPY = 0.95


SHARED_WITH_NOTE_RUN = {"R1", "R5", "R5x"}


def rates(store: Path, lens_stages_only: bool = False) -> dict[str, str]:
    records = [json.loads(line) for line in store.read_text().splitlines() if line]
    drafts = {r["story_key"]: r["result"]["text"] for r in records if r["stage"] == "P0"}
    groups: dict[str, list[tuple[float, bool, bool]]] = {"R1": [], "matched": [], "mismatched": []}
    for r in records:
        if not r["stage"].startswith("R") or r["status"] != "ok":
            continue
        base = r["stage"].removesuffix(SEES_NOTE_SUFFIX)  # "+note" condition (2026-11-18): R2x+note is mismatched
        if lens_stages_only and base in SHARED_WITH_NOTE_RUN:
            continue
        group = "R1" if base == "R1" else ("mismatched" if base.endswith("x") else "matched")
        text, draft = r["result"]["text"], drafts[r["story_key"]]
        groups[group].append(
            (similarity(draft, text), text.strip() == draft.strip(), bool(r["checks"].get("declined")))
        )
    out = {}
    for group, rows in groups.items():
        if not rows:
            out[group] = "-"
            continue
        sims = sorted(s for s, _, _ in rows)
        near = sum(s >= NEAR_COPY for s in sims)
        exact = sum(e for _, e, _ in rows)
        declined = sum(d for _, _, d in rows)
        out[group] = f"{near}/{len(rows)} near ({exact} exact), median {sims[len(sims) // 2]:.2f}" + (
            f", {declined} declined" if declined else ""
        )
    return out


def main() -> int:
    flag = "--craft-creativity-meaning-only"
    lens_stages_only = flag in sys.argv[1:]
    dirs = [Path(d) for d in sys.argv[1:] if d != flag]
    print("| Author | Run | R1 (no letter) | Letter about this story | Letter about another story |")
    print("|---|---|---|---|---|")
    for author in AUTHORS:
        for d in dirs:
            store = d / f"{author}.jsonl"
            if not store.exists():
                continue
            r = rates(store, lens_stages_only)
            print(f"| {author} | {d.name} | {r['R1']} | {r['matched']} | {r['mismatched']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
