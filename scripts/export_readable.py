"""Write one human-readable JSON file per story: the whole pipeline for that story and author.

Each file holds, in pipeline order: the human Part One and Part Two, the author's draft and note,
the four editor letters (the LETTER part the author saw, plus the editor's full answer with its
private NOTES), and every revision, each with who wrote it, the settings sent, and a few checks
(length against the draft, word similarity to the draft, remark openings/closings, declined).
Prompts are not repeated in full (they are in the result store); each step names its prompt.

Usage (project root):
    .venv/bin/python scripts/export_readable.py --configs configs/canary-v4/*.toml \
        --out-dir outputs/canary-v4/readable
Writes <out-dir>/<author>/<split>_<example>.json (existing files are overwritten: this is a view,
regenerated from the stores at any time).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.checks import closes_with_remark, opens_with_remark, similarity  # noqa: E402
from swf.data import load_tmas  # noqa: E402
from swf.parse import word_count  # noqa: E402
from swf.pipeline import (  # noqa: E402
    ROLE_EDITOR,
    STAGE_AUTHOR_NOTE,
    STAGE_CONTINUATION,
    STAGE_SELF_REVISION,
    STATUS_OK,
    attempt_of,
    is_degenerate_letter_record,
    load_config,
    stage_names,
)

LENS_DESCRIPTIONS = {
    "craft": "craft editor (how the prose and scenes work)",
    "creativity": "creativity editor (originality, avoiding the expected)",
    "hermeneutic": "meaning editor (what the story is about)",
    "author_note": "author's-aims editor (reads the author's note; judges the draft against its aims)",
}
PROMPTS = {
    "P0": "P0: continue Part One to its conclusion in about the human Part Two's length",
    "P1": "P1: the author writes a note about its draft for the editor",
    "E": "P2 wrapper + one lens (P2.1-P2.4) + letter instructions (P2.5); NOTES then LETTER",
    "R1": "P3 (sent version, 2026-11-18): revise using only your own note",
    "letter": "P4 (sent version, 2026-11-18): revise after reading one editor's letter",
}


def step(record: dict) -> dict:
    """Who wrote this, with which settings, and whether it succeeded."""
    result = record["result"]
    sent = {k: v for k, v in (result["extra"].get("sent_params") or {}).items() if k not in ("model", "n")}
    return {
        "request_id": record["request_id"],
        "written_by": result["model"],
        "role": record.get("role", "author"),
        "settings_sent": sent,
        "status": record["status"],
        "failure_reason": record["failure_reason"],
        "finish_reason": result["finish_reason"],
        "output_tokens": result["completion_tokens"],
    }


def revision_view(record: dict, draft: str, condition: str, letter_story: str | None, lens: str | None) -> dict:
    text = record["result"]["text"]
    return {
        "condition": condition,
        "prompt": PROMPTS["R1"] if record["stage"] == STAGE_SELF_REVISION else PROMPTS["letter"],
        "letter_used": None
        if lens is None
        else {"editor": LENS_DESCRIPTIONS[lens], "letter_about_story": letter_story},
        **step(record),
        "words": word_count(text),
        "length_vs_draft": round(word_count(text) / max(word_count(draft), 1), 2),
        "word_similarity_to_draft": round(similarity(draft, text), 3),
        "identical_to_draft": text.strip() == draft.strip(),
        "declined_to_revise": bool(record["checks"].get("declined")),
        "opens_with_remark": opens_with_remark(text),
        "ends_with_remark": closes_with_remark(text),
        "text": text,
    }


def story_view(story, records: dict[str, dict], config, editor_stages, matched, mismatched) -> dict:
    by_stage: dict[str, list[dict]] = {}
    for r in records.values():
        if r["story_key"] == story.key:
            by_stage.setdefault(r["stage"], []).append(r)
    draft_rec = (by_stage.get(STAGE_CONTINUATION) or [None])[0]
    draft = draft_rec["result"]["text"] if draft_rec else ""
    note_rec = (by_stage.get(STAGE_AUTHOR_NOTE) or [None])[0]
    view = {
        "story_key": story.key,
        "author_model": config.model,
        "editor_model": config.editor.model if config.editor else config.model,
        "result_store": str(config.store_path),
        "human": {
            "part_one": story.part_one,
            "part_one_words": word_count(story.part_one),
            "part_two": story.human_part_two,
            "part_two_words": word_count(story.human_part_two),
            "writing_prompt": story.writing_prompt,
        },
        "draft": None
        if draft_rec is None
        else {"prompt": PROMPTS["P0"], **step(draft_rec), "words": word_count(draft), "text": draft},
        "author_note": None
        if note_rec is None
        else {"prompt": PROMPTS["P1"], **step(note_rec), "text": note_rec["result"]["text"]},
        "letters": {},
        "revisions": {},
    }
    for lens, stage in editor_stages.items():
        tries = sorted(by_stage.get(stage, []), key=lambda r: attempt_of(r["request_id"]))
        usable = next((r for r in tries if not is_degenerate_letter_record(r) and r["status"] == STATUS_OK), None)
        view["letters"][lens.value] = {
            "editor": LENS_DESCRIPTIONS[lens.value],
            "prompt": PROMPTS["E"],
            "sees_author_note": lens.value == "author_note" or config.editors_see_author_note,
            **(step(usable) if usable else {"status": "no usable letter"}),
            "letter_sent_to_author": usable["checks"]["letter"] if usable else None,
            "full_editor_answer_with_private_notes": usable["result"]["text"] if usable else None,
            "discarded_tries": [
                {"request_id": r["request_id"], "failure_reason": r["failure_reason"]} for r in tries if r is not usable
            ],
        }
    revision_stages = [(STAGE_SELF_REVISION, "self-revision, no letter", None)]
    revision_stages += [(s, f"letter about this story ({lens.value})", lens.value) for lens, s in matched.items()]
    if config.mismatched_letters:
        revision_stages += [
            (s, f"letter about a different story ({lens.value})", lens.value) for lens, s in mismatched.items()
        ]
    for stage, condition, lens in revision_stages:
        # A revision cut off by the length limit is written again (2026-11-18, "|attempt=2"): show the
        # first usable try, and list the cut-off ones.
        tries = sorted(by_stage.get(stage, []), key=lambda r: attempt_of(r["request_id"]))
        if not tries:
            continue
        shown = next((r for r in tries if r["status"] == STATUS_OK), tries[-1])
        letter_story = (shown["donor_story_key"] or story.key) if lens else None
        view["revisions"][stage] = revision_view(shown, draft, condition, letter_story, lens)
        view["revisions"][stage]["discarded_tries"] = [
            {"request_id": r["request_id"], "status": r["status"], "failure_reason": r["failure_reason"]}
            for r in tries
            if r is not shown
        ]
    return view


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    for config_path in args.configs:
        config = load_config(config_path)
        if not config.store_path.exists():
            print(f"skip {config_path}: no store {config.store_path}")
            continue
        records = {}
        for line in config.store_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                records[r["request_id"]] = r
        keys = {r["story_key"] for r in records.values()}
        stories = [
            s
            for s in load_tmas(
                target_word_fraction=config.target_word_fraction, paragraph_window=config.paragraph_window
            )
            if s.key in keys
        ]
        editor_stages, matched, mismatched = stage_names(config.editors_see_author_note)
        out = args.out_dir / config.store_path.stem
        out.mkdir(parents=True, exist_ok=True)
        for story in stories:
            view = story_view(story, records, config, editor_stages, matched, mismatched)
            path = out / f"{story.key.replace('/', '_')}.json"
            path.write_text(json.dumps(view, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        editors = {r["result"]["model"] for r in records.values() if r.get("role") == ROLE_EDITOR}
        print(f"{config.store_path.stem}: {len(stories)} stories -> {out} (author {config.model}; editor {editors})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
