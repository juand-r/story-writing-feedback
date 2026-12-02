"""Which texts of a run are scored, and how they are split into sentences (shared by measure_run.py and
the style embedding for the analysis, so both always see exactly the same texts).

Per story: the human Part Two, the draft (P0), and every revision that is ok and not a declined note
(swf.parse.is_declined_revision, 2026-11-18), with author remarks removed (swf.clean, 2026-11-18).
"""

from swf.clean import clean_story
from swf.data import load_tmas, normalize_whitespace, sentence_spans
from swf.parse import is_declined_revision
from swf.pipeline import STAGE_CONTINUATION, STATUS_OK

HUMAN = "human"


def sentences_of(text: str) -> list[str]:
    """Normalize whitespace, then split into sentences with the Li et al. rule."""
    normalized = normalize_whitespace(text)
    return [normalized[a:b] for a, b in sentence_spans(normalized) if normalized[a:b].strip()]


def texts_to_score(records: list[dict], config) -> dict[tuple[str, str], str]:
    """(story, condition) -> text, for the human Part Two, the draft and every scorable revision."""
    ok = [r for r in records if r["status"] == STATUS_OK]
    keys = sorted({r["story_key"] for r in ok})
    stories = {
        s.key: s
        for s in load_tmas(target_word_fraction=config.target_word_fraction, paragraph_window=config.paragraph_window)
        if s.key in keys
    }
    texts: dict[tuple[str, str], str] = {(k, HUMAN): stories[k].human_part_two for k in keys}
    drafts_by_story = {r["story_key"]: r["result"]["text"] for r in ok if r["stage"] == STAGE_CONTINUATION}
    for r in ok:
        if r["stage"].startswith("R") and is_declined_revision(
            drafts_by_story.get(r["story_key"], ""), r["result"]["text"]
        ):
            continue  # an author's note declining to revise, not story text; recomputed from the text
        if r["stage"] == STAGE_CONTINUATION or r["stage"].startswith("R"):
            # Measured on the story text only: author remarks around it are removed (swf.clean).
            texts[(r["story_key"], r["stage"])] = clean_story(r["result"]["text"]).text
    return texts
