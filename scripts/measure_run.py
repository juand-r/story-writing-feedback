"""Score every text of one model's run with the flattening measures (swf/metrics).

Texts per story: the human Part Two, the draft D, and every revision (R1, R2–R5, R2x–R5x).
All texts get the same whitespace normalization and sentence splitting
(swf.data.normalize_whitespace + sentence_spans), so the human text (one newline between
paragraphs) and model text (often a blank line) are treated alike.

Usage (project root):
    .venv/bin/python scripts/measure_run.py --config configs/canary/llama-3.1-8b.toml \
        --out-dir outputs/canary-v1/measures/llama-3.1-8b [--no-thematic]

Writes per_text.csv (one row per text: thematic CV, affect shares and charge) and
per_condition.csv (style MMD² against the human texts and across-story variance relative
to human; these are set-level, so few stories give unstable numbers).
Thematic motion calls the OpenAI embedding API (paid); --no-thematic skips it.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swf.clean import clean_story  # noqa: E402
from swf.data import load_tmas, normalize_whitespace, sentence_spans  # noqa: E402
from swf.metrics.affect import affect_profile, make_hf_goemotions_scorer  # noqa: E402
from swf.metrics.style import (  # noqa: E402
    make_styledistance_embedder,
    relative_across_story_variance,
    style_mmd2,
)
from swf.metrics.thematic import MIN_SENTENCES_FOR_CV, make_openai_embedder, thematic_motion  # noqa: E402
from swf.parse import is_declined_revision  # noqa: E402
from swf.pipeline import STAGE_CONTINUATION, STATUS_OK, load_config  # noqa: E402

HUMAN = "human"
STYLE_SEED = 0


def sentences_of(text: str) -> list[str]:
    """Normalize whitespace, then split into sentences with the Li et al. rule."""
    normalized = normalize_whitespace(text)
    return [normalized[a:b] for a, b in sentence_spans(normalized) if normalized[a:b].strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-thematic", action="store_true", help="skip thematic motion (no OpenAI API calls)")
    args = parser.parse_args()

    config = load_config(args.config)
    records = [json.loads(line) for line in open(config.store_path, encoding="utf-8") if line.strip()]
    ok = [r for r in records if r["status"] == STATUS_OK]
    keys = sorted({r["story_key"] for r in ok})
    stories = {
        s.key: s
        for s in load_tmas(target_word_fraction=config.target_word_fraction, paragraph_window=config.paragraph_window)
        if s.key in keys
    }

    # (story, condition) -> text. Conditions: human, the draft stage, and each revision stage.
    texts: dict[tuple[str, str], str] = {(k, HUMAN): stories[k].human_part_two for k in keys}
    drafts_by_story = {r["story_key"]: r["result"]["text"] for r in ok if r["stage"] == STAGE_CONTINUATION}
    for r in ok:
        if r["stage"].startswith("R") and is_declined_revision(
            drafts_by_story.get(r["story_key"], ""), r["result"]["text"]
        ):
            continue  # an author's note declining to revise (2026-11-18), not story text; recomputed from the text
        if r["stage"] == STAGE_CONTINUATION or r["stage"].startswith("R"):
            # Measured on the story text only: author remarks around it are removed (swf.clean,
            # JD 2026-11-18). The stored response is not changed.
            texts[(r["story_key"], r["stage"])] = clean_story(r["result"]["text"]).text
    sents = {key: sentences_of(text) for key, text in texts.items()}

    score_fn = make_hf_goemotions_scorer()
    style_embed = make_styledistance_embedder()
    theme_embed = None
    if not args.no_thematic:
        import openai

        theme_embed = make_openai_embedder(openai.OpenAI())

    rows = []
    style_vectors: dict[tuple[str, str], np.ndarray] = {}
    for (story, condition), sentence_list in sorted(sents.items()):
        affect = affect_profile(sentence_list, score_fn)
        row = {
            "story_key": story,
            "condition": condition,
            "n_sentences": len(sentence_list),
            "n_words": len(texts[(story, condition)].split()),
            "affective_charge": affect.charge["main"],
            **{f"share_{family}": share for family, share in affect.prevalence.items()},
            "thematic_cv": None,
        }
        if theme_embed is not None and len(sentence_list) >= MIN_SENTENCES_FOR_CV:
            row["thematic_cv"] = thematic_motion(sentence_list, theme_embed).cv
        style_vectors[(story, condition)] = style_embed(sentence_list)
        rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "per_text.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Set-level style measures per condition, against the human texts of the same stories.
    by_condition: dict[str, list[str]] = defaultdict(list)
    for story, condition in style_vectors:
        by_condition[condition].append(story)
    condition_rows = []
    for condition, story_keys in sorted(by_condition.items()):
        # Compare each condition with the human texts of the SAME stories.
        model_texts = [style_vectors[(k, condition)] for k in story_keys]
        human_texts = [style_vectors[(k, HUMAN)] for k in story_keys]
        condition_rows.append(
            {
                "condition": condition,
                "n_stories": len(story_keys),
                "style_mmd2_vs_human": style_mmd2(np.vstack(human_texts), np.vstack(model_texts), seed=STYLE_SEED).mmd2,
                "style_variance_rel_human": relative_across_story_variance(model_texts, human_texts)
                if len(story_keys) > 1
                else None,
            }
        )
    with open(args.out_dir / "per_condition.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(condition_rows[0]))
        writer.writeheader()
        writer.writerows(condition_rows)
    print(f"wrote {len(rows)} texts and {len(condition_rows)} conditions to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
