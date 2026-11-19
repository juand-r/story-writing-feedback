"""Build the review dashboard's data: one JSON per (run, author, story) plus an index with summaries.

Reuses the per-story view of scripts/export_readable.py (who wrote what, settings, checks) and adds,
for every draft and revision, the story text with author remarks removed and what was removed
(swf.clean). Writes dashboard/site/data/ (regenerated from the result stores at any time).

Usage (project root): .venv/bin/python scripts/build_dashboard_data.py --runs full-validation canary-v4
"""

import argparse
import importlib.util
import json
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swf.clean import clean_story  # noqa: E402
from swf.data import load_tmas  # noqa: E402
from swf.degeneration import is_degenerate  # noqa: E402
from swf.parse import is_declined_revision  # noqa: E402
from swf.pipeline import SEES_NOTE_SUFFIX, load_config, stage_names  # noqa: E402
from swf.prompts import (  # noqa: E402
    Lens,
    author_note_prompt,
    continuation_prompt,
    editor_prompt,
    letter_revision_prompt,
    self_revision_prompt,
)

spec = importlib.util.spec_from_file_location("export_readable", ROOT / "scripts" / "export_readable.py")
readable = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readable)

OUT = ROOT / "dashboard" / "site" / "data"
RUN_DESCRIPTIONS = {
    "full-validation": "Full run: the 52 Tell Me A Story validation stories, final settings and prompts "
    "(revision prompts end with the 'make real revisions' reminder). GPT-5.5 not yet run.",
    "full-validation-note": "Full run, condition '+note': as full-validation, but the craft, creativity and "
    "meaning editors also see the author's note. Drafts, notes, R1, the author's-aims letters and R5/R5x are "
    "the same texts as in full-validation; the other letters and revisions are new (stages marked +note).",
    "canary-v4": "Test run v4: 5 test stories; revision prompts ask for real revisions (no end reminder yet).",
    "canary-v3": "Test run v3: 5 test stories; Qwen editor at Qwen's recommended settings; original revision prompts.",
}
NEAR_COPY = 0.95
# Shown in the prompt dropdowns instead of the texts each prompt is filled with (all shown on the page).
SLOT = {
    "part_one": "[PART ONE: the human opening, step 1 on the story page]",
    "draft": "[PART TWO DRAFT: the author's draft, step 2]",
    "note": "[AUTHOR'S NOTE: step 3]",
    "letter": "[EDITOR'S LETTER: the LETTER part of one editor's answer, step 4]",
}
N_WORDS = 987654321  # stands in for a word count, replaced by a readable slot below


def prompt_templates(config) -> dict[str, dict]:
    """The prompts of one run as sent, with the story texts replaced by named slots.

    Built by calling the same functions the pipeline calls (swf.prompts), so the text is exactly
    what the models received apart from the slots.
    """

    def show(prompt, words_slot: str = "") -> dict:
        user = prompt.user.replace(str(N_WORDS), words_slot)
        return {"system": prompt.system, "user": user}

    sees_note = config.editors_see_author_note
    out = {
        "P0": show(continuation_prompt(SLOT["part_one"], N_WORDS), "[N = words in the human Part Two]"),
        "P1": show(author_note_prompt(SLOT["part_one"], SLOT["draft"])),
        "R1": show(
            self_revision_prompt(
                SLOT["part_one"], SLOT["draft"], SLOT["note"], N_WORDS, reminder_at_end=config.revision_reminder_at_end
            ),
            "[N = words in the draft]",
        ),
        "letter_revision": show(
            letter_revision_prompt(
                SLOT["part_one"],
                SLOT["draft"],
                SLOT["letter"],
                N_WORDS,
                reminder_at_end=config.revision_reminder_at_end,
            ),
            "[N = words in the draft]",
        ),
    }
    for lens in Lens:
        note = SLOT["note"] if lens is Lens.AUTHOR_NOTE or sees_note else None
        out[f"E_{lens.value}"] = show(editor_prompt(lens, SLOT["part_one"], SLOT["draft"], note))
    return out


def load_groups() -> dict[str, str]:
    import csv

    with open(ROOT / "annotations" / "tmas_prompt_groups.csv", encoding="utf-8") as handle:
        return {row["story_key"]: row["prompt_group"] for row in csv.DictReader(handle)}


def enrich(view: dict) -> dict:
    """Add cleaned story text and flags to the draft and every revision."""
    draft = view["draft"]["text"] if view.get("draft") else ""
    if view.get("draft"):
        cleaned = clean_story(draft)
        view["draft"].update(
            story_text=cleaned.text,
            removed_start=cleaned.removed_start,
            removed_end=cleaned.removed_end,
            word_salad=is_degenerate(draft),
        )
    for rev in view["revisions"].values():
        text = rev["text"]
        declined = is_declined_revision(draft, text)
        cleaned = clean_story(text) if not declined else None
        rev.update(
            declined_to_revise=declined,
            story_text=cleaned.text if cleaned else text,
            removed_start=cleaned.removed_start if cleaned else [],
            removed_end=cleaned.removed_end if cleaned else [],
            word_salad=is_degenerate(text),
            near_copy=rev["word_similarity_to_draft"] >= NEAR_COPY,
        )
    for letter in view["letters"].values():
        full = letter.get("full_editor_answer_with_private_notes")
        letter["word_salad"] = bool(full and is_degenerate(full))
    return view


def summarize(views: list[dict]) -> dict:
    groups = {"R1": [], "matched": [], "mismatched": []}
    for v in views:
        for stage, rev in v["revisions"].items():
            base = stage.removesuffix(SEES_NOTE_SUFFIX)
            key = "R1" if base == "R1" else ("mismatched" if base.endswith("x") else "matched")
            groups[key].append(rev)
    out = {"stories": len(views)}
    for key, revs in groups.items():
        sims = [r["word_similarity_to_draft"] for r in revs]
        out[key] = {
            "n": len(revs),
            "near_copies": sum(r["near_copy"] for r in revs),
            "identical": sum(r["identical_to_draft"] for r in revs),
            "median_similarity": round(statistics.median(sims), 2) if sims else None,
            "median_length_vs_draft": round(statistics.median(r["length_vs_draft"] for r in revs), 2) if revs else None,
        }
    revs = [r for v in views for r in v["revisions"].values()]
    letters = [lt for v in views for lt in v["letters"].values()]
    out["revisions_with_remarks_removed"] = sum(bool(r["removed_start"] or r["removed_end"]) for r in revs)
    out["declined_revisions"] = sum(r["declined_to_revise"] for r in revs)
    out["word_salad_texts"] = (
        sum(r["word_salad"] for r in revs)
        + sum(bool(v.get("draft") and v["draft"]["word_salad"]) for v in views)
        + sum(lt["word_salad"] for lt in letters)
    )
    out["letters"] = len([lt for lt in letters if lt.get("letter_sent_to_author")])
    out["discarded_letter_tries"] = sum(len(lt["discarded_tries"]) for lt in letters)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    groups = load_groups()
    all_stories = {s.key: s for s in load_tmas()}
    index = {"runs": []}
    for run in args.runs:
        run_entry = {"name": run, "description": RUN_DESCRIPTIONS.get(run, run), "authors": []}
        for config_path in sorted((ROOT / "configs" / run).glob("*.toml")):
            config = load_config(config_path)
            store = ROOT / config.store_path
            if not store.exists():
                continue
            if "prompts" not in run_entry:  # the prompts are the same for every author of a run
                (OUT / "prompts").mkdir(exist_ok=True)
                (OUT / "prompts" / f"{run}.json").write_text(json.dumps(prompt_templates(config), ensure_ascii=False))
                run_entry["prompts"] = f"prompts/{run}.json"
                run_entry["editors_see_author_note"] = config.editors_see_author_note
            records = {}
            for line in store.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    records[r["request_id"]] = r
            keys = sorted({r["story_key"] for r in records.values()})
            editor_stages, matched, mismatched = stage_names(config.editors_see_author_note)
            views = []
            author_dir = OUT / run / config.store_path.stem
            author_dir.mkdir(parents=True)
            for key in keys:
                view = enrich(
                    readable.story_view(all_stories[key], records, config, editor_stages, matched, mismatched)
                )
                view["prompt_group"] = groups.get(key)
                views.append(view)
                (author_dir / f"{key.replace('/', '_')}.json").write_text(json.dumps(view, ensure_ascii=False))
            complete = [v for v in views if len(v["revisions"]) == 9]
            run_entry["authors"].append(
                {
                    "name": config.store_path.stem,
                    "model": config.model,
                    "editor": config.editor.model if config.editor else config.model,
                    "stories": [
                        {
                            "key": v["story_key"],
                            "file": f"{run}/{config.store_path.stem}/{v['story_key'].replace('/', '_')}.json",
                            "prompt_group": v["prompt_group"],
                            "writing_prompt": v["human"]["writing_prompt"][:200],
                            "complete": len(v["revisions"]) == 9,
                            "has_draft": v["draft"] is not None,
                        }
                        for v in views
                    ],
                    "summary": summarize(complete),
                    "records": len(records),
                }
            )
            name = f"{run}/{config.store_path.stem}"
            print(f"{name}: {len(views)} stories ({len(complete)} complete), {len(records)} records")
        index["runs"].append(run_entry)
    (OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    size = sum(f.stat().st_size for f in OUT.rglob("*.json")) / 1e6
    print(f"wrote {OUT} ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
