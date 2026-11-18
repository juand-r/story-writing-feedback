"""Tests for swf/prompts.py: verbatim copies of the brainstorm prompts and template filling."""

from pathlib import Path

import pytest

from swf import prompts
from swf.prompts import (
    LENS_TEMPLATES,
    LETTER_TEMPLATES,
    Lens,
    author_note_prompt,
    continuation_prompt,
    editor_prompt,
    fill,
    letter_revision_prompt,
    placeholders,
    self_revision_prompt,
)

BRAINSTORM = Path("initial-brainstorm.txt").read_text(encoding="utf-8")

VERBATIM_TEMPLATES = {
    "P0_SYSTEM": set(),
    "P0_USER": {"n_words", "story_so_far"},
    "P1_SYSTEM": set(),
    "P1_USER": set(),
    "P2_WRAPPER": {"prefix", "draft", "lens", "letter"},
    "P2_1_CRAFT_LENS": set(),
    "P2_2_CREATIVITY_LENS": set(),
    "P2_3_HERMENEUTIC_LENS": set(),
    "P2_4_AUTHOR_NOTE_LENS": {"author_note"},
    "P2_5_LETTER": set(),
    "P2_5_LETTER_AUTHOR_NOTE_EDITOR": set(),
    "P3_SELF_REVISION": {"n_draft_words", "prefix", "draft", "author_note"},
    "P4_EDITOR_LETTER_REVISION": {"n_draft_words", "prefix", "draft", "editor_letter"},
}

# First and last few words of each template, checked against the brainstorm by hand on 2026-11-17,
# so a template cut short at either end is caught.
EXPECTED_ENDS = {
    "P0_SYSTEM": ("You are a fiction writer.", "around your continuation."),
    "P0_USER": ("Continue this story to its conclusion", "STORY SO FAR:\n{story_so_far}"),
    "P1_SYSTEM": ("You wrote Part Two of the story below", "Your draft is about to go to an editor."),
    "P1_USER": ("Before the draft goes to your editor", "## What I'd like you to look at"),
    "P2_WRAPPER": ("You are a fiction editor at a literary magazine.", "{lens}\n\n{letter}"),
    "P2_1_CRAFT_LENS": ("Read the whole story twice.", "and where it is already working."),
    "P2_2_CREATIVITY_LENS": ("Read the whole story twice.", "and where it already is."),
    "P2_3_HERMENEUTIC_LENS": ("Read the whole story twice.", "and where it already does."),
    "P2_4_AUTHOR_NOTE_LENS": ("The author of Part Two has sent this note", "and where it already achieves them."),
    "P2_5_LETTER": ("When you have finished your notes", "What the revision should achieve: described, not drafted."),
    "P2_5_LETTER_AUTHOR_NOTE_EDITOR": ("When you have finished your notes", "described, not drafted."),
    "P3_SELF_REVISION": ("Below are the story's fixed opening", "YOUR NOTE TO THE EDITOR:\n{author_note}"),
    "P4_EDITOR_LETTER_REVISION": ("Below are the story's fixed opening", "EDITOR'S LETTER:\n{editor_letter}"),
}


@pytest.mark.parametrize("name", sorted(VERBATIM_TEMPLATES))
def test_template_is_verbatim_substring_of_brainstorm(name):
    template = getattr(prompts, name)
    assert template in BRAINSTORM


@pytest.mark.parametrize("name", sorted(VERBATIM_TEMPLATES))
def test_template_starts_and_ends_where_expected(name):
    start, end = EXPECTED_ENDS[name]
    template = getattr(prompts, name)
    assert template.startswith(start) and template.endswith(end)


@pytest.mark.parametrize("name", sorted(VERBATIM_TEMPLATES))
def test_template_placeholders(name):
    assert placeholders(getattr(prompts, name)) == VERBATIM_TEMPLATES[name]


def test_special_characters_preserved():
    assert "text – no commentary" in prompts.P0_SYSTEM  # en dash
    assert "«guillemets»" in prompts.P2_WRAPPER
    assert "CONCUR — the story does" in prompts.P2_5_LETTER_AUTHOR_NOTE_EDITOR  # em dash
    assert "## What I'm least sure about" in prompts.P1_USER  # straight apostrophe, as in the brainstorm
    assert "</author_note>\n\n\nRead the author's note" in prompts.P2_4_AUTHOR_NOTE_LENS  # two blank lines kept


def test_letter_variants_differ_where_the_brainstorm_does():
    assert "No more than 600 words in total." in prompts.P2_5_LETTER
    assert "No more than 750 words in total." in prompts.P2_5_LETTER_AUTHOR_NOTE_EDITOR
    assert "## 2. Your aims and my reading" in prompts.P2_5_LETTER_AUTHOR_NOTE_EDITOR
    assert "Your aims" not in prompts.P2_5_LETTER


def test_fill_rejects_missing_and_unknown_values():
    with pytest.raises(ValueError, match="missing"):
        fill(prompts.P0_USER, n_words=10)
    with pytest.raises(ValueError, match="unknown"):
        fill(prompts.P0_USER, n_words=10, story_so_far="x", extra="y")


def test_fill_inserts_values_literally():
    story = "She wrote {draft} and {n_words} on the wall."
    filled = fill(prompts.P0_USER, n_words=7, story_so_far=story)
    assert filled.endswith("STORY SO FAR:\n" + story)
    assert "approximately 7 words" in filled


def test_continuation_prompt():
    prompt = continuation_prompt("Once upon a time.", 812)
    assert prompt.system == prompts.P0_SYSTEM
    assert prompt.user == prompts.P0_USER.replace("{n_words}", "812").replace("{story_so_far}", "Once upon a time.")


def test_author_note_prompt_appends_story_after_verbatim_instructions():
    prompt = author_note_prompt("PREFIX TEXT", "DRAFT TEXT")
    assert prompt.system == prompts.P1_SYSTEM
    assert prompt.user == (prompts.P1_USER + "\n\nPART ONE (fixed):\nPREFIX TEXT\n\nPART TWO (your draft):\nDRAFT TEXT")


@pytest.mark.parametrize("lens", list(Lens))
def test_editor_prompt_combines_wrapper_lens_and_letter(lens):
    note = "MY NOTE" if lens is Lens.AUTHOR_NOTE else None
    prompt = editor_prompt(lens, "PREFIX TEXT", "DRAFT TEXT", note)
    assert prompt.system is None
    lens_text = LENS_TEMPLATES[lens].replace("{author_note}", "MY NOTE")
    expected = (
        prompts.P2_WRAPPER.replace("{prefix}", "PREFIX TEXT")
        .replace("{draft}", "DRAFT TEXT")
        .replace("{lens}", lens_text)
        .replace("{letter}", LETTER_TEMPLATES[lens])
    )
    assert prompt.user == expected
    assert placeholders(prompt.user) == set()


def test_author_note_editor_uses_its_letter_variant():
    prompt = editor_prompt(Lens.AUTHOR_NOTE, "P", "D", "N")
    assert prompts.P2_5_LETTER_AUTHOR_NOTE_EDITOR in prompt.user
    assert "<author_note>\nN\n</author_note>" in prompt.user
    for lens in (Lens.CRAFT, Lens.CREATIVITY, Lens.HERMENEUTIC):
        assert prompts.P2_5_LETTER in editor_prompt(lens, "P", "D").user


def test_author_note_editor_requires_the_note():
    with pytest.raises(ValueError):
        editor_prompt(Lens.AUTHOR_NOTE, "P", "D")


def test_other_editors_see_the_note_only_when_given():
    for lens in (Lens.CRAFT, Lens.CREATIVITY, Lens.HERMENEUTIC):
        without = editor_prompt(lens, "P", "D").user
        with_note = editor_prompt(lens, "P", "D", "NOTE TEXT").user
        assert "<author_note>" not in without and "NOTE TEXT" not in without
        block = prompts.AUTHOR_NOTE_BLOCK.format(author_note="NOTE TEXT")
        # The note block comes right before the lens's own, unchanged instructions.
        assert block + prompts.LENS_TEMPLATES[lens] in with_note
        assert with_note.replace(block, "") == without


def test_author_note_block_is_the_verbatim_opening_of_p2_4():
    assert prompts.P2_4_AUTHOR_NOTE_LENS.startswith(prompts.AUTHOR_NOTE_BLOCK)
    assert prompts.AUTHOR_NOTE_BLOCK.startswith("The author of Part Two has sent this note")
    assert prompts.AUTHOR_NOTE_BLOCK.rstrip().endswith("</author_note>")


def test_revision_prompts():
    self_revision = self_revision_prompt("P", "D", "N", 512)
    assert self_revision.system is None
    assert "approximately 512 words" in self_revision.user
    assert self_revision.user.endswith("YOUR NOTE TO THE EDITOR:\nN")
    letter_revision = letter_revision_prompt("P", "D", "L", 512)
    assert letter_revision.system is None
    assert "approximately 512 words" in letter_revision.user
    assert letter_revision.user.endswith("EDITOR'S LETTER:\nL")
    assert "PART ONE (fixed):\nP\n\nPART TWO (your draft):\nD" in letter_revision.user


def test_revision_prompts_sent_add_jds_sentences_after_the_instructions():
    """JD 2026-11-18: the verbatim P3/P4 stay; the sent versions add one sentence (P3) or two (P4)."""
    end = "Write only the revised Part Two, as it would appear on the page."
    self_extra = "Make real revisions; do not return the draft unchanged."
    letter_extra = (
        "Make real revisions; do not return the draft unchanged. If you *really* think your draft needs no "
        "revisions, please say so briefly and why, rather than writing the draft."
    )
    assert prompts.P3_SELF_REVISION_SENT == prompts.P3_SELF_REVISION.replace(end, f"{end} {self_extra}")
    assert prompts.P4_EDITOR_LETTER_REVISION_SENT == prompts.P4_EDITOR_LETTER_REVISION.replace(
        end, f"{end} {letter_extra}"
    )
    assert "set aside any you do not" in prompts.P4_EDITOR_LETTER_REVISION_SENT  # kept
    assert "If you *really*" not in prompts.P3_SELF_REVISION_SENT
    built = prompts.letter_revision_prompt("P1 text", "draft text", "the letter", 100).user
    assert letter_extra in built and "approximately 100 words" in built and built.endswith("the letter")
    built = prompts.self_revision_prompt("P1 text", "draft text", "my note", 100).user
    assert self_extra in built and built.endswith("my note")


def test_end_reminder_option_appends_the_request_after_the_letter_or_note():
    built = prompts.letter_revision_prompt("P1", "draft", "the letter", 100, reminder_at_end=True).user
    assert built.endswith("EDITOR'S LETTER:\nthe letter\n\n" + prompts.END_REMINDER_LETTER)
    assert prompts.END_REMINDER_LETTER.startswith("Now write your revised Part Two. Make real revisions;")
    built = prompts.self_revision_prompt("P1", "draft", "my note", 100, reminder_at_end=True).user
    assert (
        built.endswith("my note\n\n" + prompts.END_REMINDER_SELF) and "If you *really*" not in prompts.END_REMINDER_SELF
    )
    default = prompts.letter_revision_prompt("P1", "draft", "the letter", 100).user
    assert default.endswith("the letter")  # off by default
