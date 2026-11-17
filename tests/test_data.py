"""Tests for swf/data.py: whitespace, sentence boundaries, the cut, and all 230 TMAS stories."""

import json
from collections import Counter

import pytest

from swf.data import (
    CUT_PARAGRAPH,
    CUT_SENTENCE,
    DEFAULT_PARAGRAPH_WINDOW,
    DEFAULT_TARGET_WORD_FRACTION,
    PARAGRAPH_SEP,
    SECTION_SEP,
    TMAS_SPLITS,
    choose_cut,
    is_safe_cut,
    load_tmas,
    load_tmas_with_cuts,
    normalize_whitespace,
    part_separator,
    sentence_spans,
    split_story,
)

N_TMAS_STORIES = 230


@pytest.fixture(scope="module")
def all_stories():
    return load_tmas_with_cuts()


def sentences(text: str) -> list[str]:
    return [text[start:end] for start, end in sentence_spans(text)]


# ---------------------------------------------------------------- whitespace


def test_normalize_removes_indents_and_keeps_paragraphs():
    raw = "        It was late.  He  slept.\n\tShe woke. \n        Morning came.   "
    assert normalize_whitespace(raw) == "It was late. He slept.\nShe woke.\nMorning came."


def test_normalize_turns_blank_lines_into_one_section_break():
    raw = "    One.\n\n\n        Two.\n        \n        Three.\n\n\n"
    assert normalize_whitespace(raw) == f"One.{SECTION_SEP}Two.{SECTION_SEP}Three."


def test_normalize_rejects_empty_text():
    with pytest.raises(ValueError):
        normalize_whitespace(" \n\t\n ")


# ---------------------------------------------------------------- sentence rule (Li et al., Appendix A)


def test_li_rule_basic_and_closing_quote():
    assert sentences("He left. She stayed.") == ["He left.", "She stayed."]
    # Terminal punctuation followed by a closing quote, then an uppercase word.
    assert sentences("“Go home.” He went.") == ["“Go home.”", "He went."]


def test_li_rule_does_not_split_before_lowercase_attribution():
    assert sentences("“Stop!” she said. Then she left.") == ["“Stop!” she said.", "Then she left."]


def test_li_rule_splits_before_opening_quote_and_bracket():
    assert sentences("He waited. “Now?” (Not yet.) [End.]") == ["He waited.", "“Now?”", "(Not yet.)", "[End.]"]


def test_paragraph_end_is_always_a_sentence_boundary():
    assert sentences("[Mission Date 05.22.3025]\nIt was dark") == ["[Mission Date 05.22.3025]", "It was dark"]


def test_li_rule_splits_after_abbreviation_but_cut_refuses_it():
    # The paper's rule splits after "Dr." (followed by space + uppercase); we count it as
    # they would, but never end Part One there.
    text = "He saw Dr. Brooks. She nodded."
    assert sentences(text) == ["He saw Dr.", "Brooks.", "She nodded."]
    assert not is_safe_cut(text, len("He saw Dr."))
    assert is_safe_cut(text, len("He saw Dr. Brooks."))


# ---------------------------------------------------------------- the cut


def test_cut_never_lands_inside_a_quotation():
    # Paragraph of 40 words: words 0-9 narration, then a long multi-sentence speech.
    narration = "Ann sat down at the old table and waited."  # 9 words
    speech = "“I came here. I saw the house. I knew it was over. I left again. I am still sorry.”"
    tail = " ".join(["She cried."] * 10)
    text = f"{narration} {speech} {tail}"
    spans = sentence_spans(text)
    # The target falls inside the speech; no paragraph break exists, so the sentence fallback is used.
    boundary, method = choose_cut(text, spans, target_word_fraction=0.4, paragraph_window=0.05)
    assert method == CUT_SENTENCE
    part_one = text[: boundary.end]
    assert part_one.count("“") == part_one.count("”"), part_one
    assert part_one.endswith(("waited.", "sorry.”"))


def test_cut_prefers_paragraph_break_within_window_over_closer_sentence():
    para = " ".join(["Word word word word."] * 5)  # 20 words, 5 sentences
    text = PARAGRAPH_SEP.join([para, para, para, para, para])  # 100 words; breaks at 20/40/60/80 %
    boundary, method = choose_cut(text, sentence_spans(text), 0.42, 0.05)
    assert method == CUT_PARAGRAPH
    assert boundary.word_fraction == pytest.approx(0.40)


def test_cut_falls_back_to_sentence_when_no_paragraph_break_in_window():
    para = " ".join(["Word word word word."] * 5)
    text = PARAGRAPH_SEP.join([para, para, para, para, para])
    boundary, method = choose_cut(text, sentence_spans(text), 0.50, 0.05)  # nearest break is 10 points away
    assert method == CUT_SENTENCE
    assert boundary.word_fraction == pytest.approx(0.48)
    assert PARAGRAPH_SEP not in text[boundary.end : boundary.start]


def test_paragraph_break_before_punctuation_only_line_is_not_a_candidate():
    para = " ".join(["Word word word word."] * 5)
    text = PARAGRAPH_SEP.join([para, para, "…", para, para, para])
    # The break after paragraph 2 (40 %) is followed by "…", so it must not be used.
    boundary, method = choose_cut(text, sentence_spans(text), 0.40, 0.05)
    assert not text[boundary.start :].startswith("…")
    assert method == CUT_SENTENCE  # the only paragraph break within the window was refused


def test_paragraph_ending_in_open_quotation_is_not_a_candidate():
    para = " ".join(["Word word word word."] * 5)
    speech_open = "“" + " ".join(["Word word word word."] * 5)  # speech continues into the next paragraph
    text = PARAGRAPH_SEP.join([para, speech_open, "“Word word.”", para, para])  # 82 words
    # Without the quotation check, the break after the open speech (40/82) would be closest to 0.49.
    boundary, method = choose_cut(text, sentence_spans(text), 0.49, 0.05)
    assert method == CUT_PARAGRAPH
    assert boundary.word_fraction == pytest.approx(42 / 82)


def test_choose_cut_rejects_bad_target():
    text = "One. Two. Three."
    with pytest.raises(ValueError):
        choose_cut(text, sentence_spans(text), 1.0, 0.05)


# ---------------------------------------------------------------- all 230 real stories


def test_loads_all_stories_with_unique_keys(all_stories):
    keys = [story.key for story, _ in all_stories]
    assert len(keys) == N_TMAS_STORIES
    assert len(set(keys)) == N_TMAS_STORIES
    assert {key.split("/")[0] for key in keys} == set(TMAS_SPLITS)


def test_parts_reconstruct_full_text_exactly(all_stories):
    for story, _ in all_stories:
        separator = part_separator(story)
        assert story.part_one + separator + story.human_part_two == story.full_text, story.key
        assert separator in {PARAGRAPH_SEP, SECTION_SEP, " "}, (story.key, separator)
        assert story.part_one == story.part_one.strip() and story.human_part_two == story.human_part_two.strip()


def test_cut_lands_on_sentence_boundary(all_stories):
    for story, _ in all_stories:
        n_one = len(sentence_spans(story.part_one))
        n_two = len(sentence_spans(story.human_part_two))
        assert n_one == story.n_sentences_part_one, story.key
        assert n_one + n_two == story.n_sentences_total == len(sentence_spans(story.full_text)), story.key
        assert is_safe_cut(story.full_text, len(story.part_one)), story.key


def test_cut_is_not_inside_dialogue(all_stories):
    """Independent check: the last paragraph of Part One has no unclosed curly quotation."""
    for story, _ in all_stories:
        last_paragraph = story.part_one.split(PARAGRAPH_SEP)[-1]
        assert last_paragraph.count("“") <= last_paragraph.count("”"), (story.key, last_paragraph[-200:])


def test_cut_methods_and_fractions(all_stories):
    methods = Counter(cut.method for _, cut in all_stories)
    # Recorded on 2026-11-17: 226 stories have a paragraph break within 35-45 % of their words.
    assert methods == {CUT_PARAGRAPH: 226, CUT_SENTENCE: 4}
    for story, cut in all_stories:
        words_one = len(story.part_one.split())
        assert cut.part_one_word_fraction == pytest.approx(words_one / len(story.full_text.split()))
        if cut.method == CUT_PARAGRAPH:
            assert abs(cut.part_one_word_fraction - DEFAULT_TARGET_WORD_FRACTION) <= DEFAULT_PARAGRAPH_WINDOW
            assert PARAGRAPH_SEP in part_separator(story)
        else:
            assert part_separator(story) == " "


def test_normalized_text_has_no_stray_whitespace(all_stories):
    for story, _ in all_stories:
        assert "\t" not in story.full_text and "  " not in story.full_text, story.key
        assert "\n\n\n" not in story.full_text, story.key
        for line in story.full_text.split(PARAGRAPH_SEP):
            assert line == line.strip(), story.key


def test_manual_fixes_applied(all_stories):
    by_key = {story.key: story for story, _ in all_stories}
    clean_copy = by_key["train/example_065"].full_text
    assert "Clean Copy" not in clean_copy and "Word count" not in clean_copy
    assert len(clean_copy.split()) == 1178  # the author's own count of the clean copy
    assert "Word count" not in by_key["train/example_084"].full_text
    assert not by_key["train/example_080"].full_text.startswith('"')
    assert by_key["train/example_080"].full_text.startswith("Dr. Silas Smirk")


def test_no_other_story_contains_metadata_lines(all_stories):
    for story, _ in all_stories:
        assert "Word count:" not in story.full_text and "Clean Copy" not in story.full_text, story.key


def test_writing_prompt_is_kept(all_stories):
    story = all_stories[0][0]
    with open("data/tmas/train.jsonl", encoding="utf-8") as handle:
        first = json.loads(handle.readline())
    assert story.key == f"train/{first['example_id']}"
    assert story.writing_prompt == first["inputs"]


def test_split_story_is_deterministic():
    raw = "        A cat sat. It slept.\n        A dog came. It barked loudly.\n        They played. The end came."
    assert split_story("x/1", "p", raw) == split_story("x/1", "p", raw)


def test_load_tmas_rejects_unknown_split():
    with pytest.raises(ValueError):
        load_tmas(splits=("dev",))
