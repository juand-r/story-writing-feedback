"""Run the remark remover over every human-written text in TMAS; it must remove nothing.

Human Part One and Part Two contain no remarks about a writing task, so any change here is a false
removal. Run after every change to swf/clean.py (the first version cut a human Part Two that opens
"Of course, that's where I found myself"; found 2026-11-18).

Usage (project root): .venv/bin/python scripts/check_clean_on_human.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.clean import clean_story  # noqa: E402
from swf.data import load_tmas  # noqa: E402


def main() -> int:
    stories = load_tmas()
    changed = []
    for story in stories:
        for part, text in (("part_one", story.part_one), ("human_part_two", story.human_part_two)):
            cleaned = clean_story(text)
            if cleaned.changed:
                changed.append((story.key, part, cleaned.removed_start, cleaned.removed_end))
    print(f"{len(stories)} stories, {2 * len(stories)} human texts, {len(changed)} changed")
    for key, part, start, end in changed:
        print(f"CHANGED {key} {part}\n  start: {start}\n  end: {end}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
