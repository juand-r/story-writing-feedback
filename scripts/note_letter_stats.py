"""Letters of the craft, creativity and meaning editors with and without the author's note (2026-11-19).

For each author: how many of those letters' prompts contain the author's note exactly once, and how
many letters mention the author's aims or note, found by a word search (AIMS_WORDS). The no-note run is
the baseline for the word search: a letter can say "intent" without having seen any note.

Usage (project root):
    .venv/bin/python scripts/note_letter_stats.py outputs/full-validation outputs/full-validation-note
"""

import json
import re
import sys
from pathlib import Path

AUTHORS = ["qwen3.8-27b", "gemma-4-31b", "opus-5.5", "llama-3.1-8b"]
LENS_STAGES = {"E_craft", "E_creativity", "E_hermeneutic"}
AIMS_WORDS = re.compile(
    r"\b(aim|aims|your note|author's note|the note|you say|you wanted|you intend|your intent|intent|intention)\b",
    re.IGNORECASE,
)


def stats(store: Path) -> str:
    records = [json.loads(line) for line in store.read_text().splitlines() if line.strip()]
    notes = {r["story_key"]: r["result"]["text"] for r in records if r["stage"] == "P1" and r["status"] == "ok"}
    letters = [r for r in records if r["stage"].split("+")[0] in LENS_STAGES and r["status"] == "ok"]
    if not letters:
        return "-"
    with_note = sum(r["result"]["request"]["user"].count(notes[r["story_key"]]) == 1 for r in letters)
    aims = sum(bool(AIMS_WORDS.search(r["checks"]["letter"])) for r in letters)
    return f"{len(letters)} letters; note in prompt {with_note}; letters mentioning aims or note {aims}"


def main() -> int:
    print("| Author | Run | Craft, creativity and meaning letters |")
    print("|---|---|---|")
    for author in AUTHORS:
        for d in map(Path, sys.argv[1:]):
            store = d / f"{author}.jsonl"
            if store.exists():
                print(f"| {author} | {d.name} | {stats(store)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
