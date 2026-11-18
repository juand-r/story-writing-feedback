"""Tests for swf/parse.py."""

import pytest

from swf.parse import (
    AUTHOR_NOTE_LETTER_HEADINGS,
    STANDARD_LETTER_HEADINGS,
    LetterParseError,
    check_letter_headings,
    check_quotations,
    check_revision_length,
    extract_letter,
    word_count,
)
from swf.prompts import Lens

LETTER_BODY = "## 1. My reading\nIt is about loss.\n## 2. What to keep\n«the rain»\n## 3. Revisions\n1. GLOBAL."


@pytest.mark.parametrize("heading", ["LETTER", "## LETTER", "**LETTER**", "LETTER:", "# LETTER  ", "### **LETTER**"])
def test_extract_letter_accepts_heading_styles(heading):
    response = f"NOTES\nI will write my LETTER later.\n\n{heading}\n{LETTER_BODY}\n"
    assert extract_letter(response) == LETTER_BODY


def test_extract_letter_ignores_the_word_inside_a_sentence():
    with pytest.raises(LetterParseError, match="found 0"):
        extract_letter("NOTES\nThe LETTER follows below.\n## 1. My reading")


def test_extract_letter_fails_when_heading_appears_twice():
    with pytest.raises(LetterParseError, match="found 2"):
        extract_letter(f"LETTER\n{LETTER_BODY}\nLETTER\nagain")


def test_extract_letter_fails_when_nothing_follows():
    with pytest.raises(LetterParseError, match="nothing follows"):
        extract_letter("NOTES\nnotes\nLETTER\n   \n")


def test_letter_heading_is_case_insensitive():
    # Changed 2026-11-17 after red-team review 3: "Letter" as a heading line is accepted.
    assert extract_letter(f"Letter\n{LETTER_BODY}") == LETTER_BODY.strip()


def test_check_letter_headings_ok():
    result = check_letter_headings(LETTER_BODY, Lens.CRAFT)
    assert result.ok and result.required == STANDARD_LETTER_HEADINGS


def test_check_letter_headings_author_note_variant_needs_four():
    result = check_letter_headings(LETTER_BODY, Lens.AUTHOR_NOTE)
    assert not result.ok
    assert result.required == AUTHOR_NOTE_LETTER_HEADINGS
    assert result.missing == ("## 2. Your aims and my reading", "## 3. What to keep", "## 4. Revisions")


def test_check_letter_headings_detects_wrong_order():
    swapped = "## 2. What to keep\nx\n## 1. My reading\ny\n## 3. Revisions\nz"
    result = check_letter_headings(swapped, Lens.HERMENEUTIC)
    assert result.missing == () and not result.in_order and not result.ok


def test_check_quotations():
    story = "The rain fell\non the  roof. She waited."
    response = "Keep «The rain fell» and «on the roof.» but not «the snow»."
    results = check_quotations(response, story)
    assert [r.quotation for r in results] == ["The rain fell", "on the roof.", "the snow"]
    assert [r.verbatim for r in results] == [True, False, False]
    assert [r.verbatim_ignoring_whitespace for r in results] == [True, True, False]


def test_check_quotations_none():
    assert check_quotations("No quotes here.", "story") == []


def test_word_count():
    assert word_count("  one two\nthree\tfour  ") == 4
    assert word_count("") == 0


@pytest.mark.parametrize(("revision_words", "within"), [(90, True), (110, True), (89, False), (111, False)])
def test_check_revision_length(revision_words, within):
    result = check_revision_length("w " * 100, "w " * revision_words)
    assert result.draft_words == 100 and result.revision_words == revision_words
    assert result.within_tolerance is within


def test_check_revision_length_rejects_empty_draft():
    with pytest.raises(ValueError):
        check_revision_length("", "words")


def test_notes_after_the_letter_are_rejected():
    from swf.parse import LetterParseError, extract_letter

    response = "NOTES\nprivate\n\nLETTER\n## 1. My reading\nfine\n\n## NOTES\nmore private notes"
    with pytest.raises(LetterParseError, match="NOTES"):
        extract_letter(response)
    assert extract_letter("NOTES\nprivate\n\nLETTER\n## 1. My reading\nThese notes matter.").startswith("## 1.")


def test_letter_heading_any_case_and_notes_variants_blocked():
    from swf.parse import LetterParseError, extract_letter

    assert extract_letter("NOTES\nx\n\n## Letter\n## 1. My reading\nok").startswith("## 1.")
    with pytest.raises(LetterParseError):
        extract_letter("NOTES\nx\n\nLETTER\n## 1. My reading\nok\n\nNOTES (private)\nsecret")
    # "letter" inside a sentence is not a heading
    with pytest.raises(LetterParseError):
        extract_letter("NOTES\nThis letter is short.\n")
