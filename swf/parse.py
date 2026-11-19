"""Parse model outputs: the editor's LETTER, its headings, «quotations», and word counts."""

import math
import re
from dataclasses import dataclass

from swf.prompts import Lens

LETTER_HEADING = "LETTER"
NOTES_HEADING = "NOTES"  # P2.1–P2.4: private notes come first, under this heading
# Markdown decoration a model may put around a heading line: "## LETTER", "**LETTER**", "LETTER:".
_HEADING_DECORATION = "#*_: \t"

STANDARD_LETTER_HEADINGS = ("## 1. My reading", "## 2. What to keep", "## 3. Revisions")
AUTHOR_NOTE_LETTER_HEADINGS = (
    "## 1. My reading",
    "## 2. Your aims and my reading",
    "## 3. What to keep",
    "## 4. Revisions",
)
REQUIRED_LETTER_HEADINGS: dict[Lens, tuple[str, ...]] = {
    Lens.CRAFT: STANDARD_LETTER_HEADINGS,
    Lens.CREATIVITY: STANDARD_LETTER_HEADINGS,
    Lens.HERMENEUTIC: STANDARD_LETTER_HEADINGS,
    Lens.AUTHOR_NOTE: AUTHOR_NOTE_LETTER_HEADINGS,
}
LENGTH_TOLERANCE = 0.10  # P3/P4: "no more than 10% longer or shorter"

_GUILLEMET_RE = re.compile(r"«(.*?)»", re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")


class LetterParseError(ValueError):
    """The editor response has no LETTER heading, or more than one."""


def word_count(text: str) -> int:
    """Count whitespace-separated words."""
    return len(text.split())


def _is_letter_heading(line: str) -> bool:
    # Case-insensitive: "## Letter" is the same heading. Still the whole line, so the word
    # "letter" inside a sentence never counts.
    return line.strip(_HEADING_DECORATION).upper() == LETTER_HEADING


def _is_notes_heading(line: str) -> bool:
    # Any line that starts with the word NOTES, in any case ("Notes:", "NOTES (private)"): the
    # editor's private notes must never reach the author.
    return re.match(rf"{NOTES_HEADING}\b", line.strip(_HEADING_DECORATION).upper()) is not None


def extract_letter(response: str) -> str:
    """Return everything after the LETTER heading line, stripped.

    A heading line is a line whose only content is "LETTER", optionally decorated
    with markdown ("## LETTER", "**LETTER**", "LETTER:"). The word LETTER inside a
    sentence does not count.

    Args:
        response: Full editor response (NOTES then LETTER).

    Returns:
        The letter text without its heading.

    Raises:
        LetterParseError: If there is no LETTER heading, more than one, nothing after it,
            or a NOTES heading after it (the editor's private notes would reach the author).
    """
    lines = response.split("\n")
    heading_indices = [index for index, line in enumerate(lines) if _is_letter_heading(line)]
    if len(heading_indices) != 1:
        raise LetterParseError(f"expected exactly one {LETTER_HEADING} heading line, found {len(heading_indices)}")
    letter = "\n".join(lines[heading_indices[0] + 1 :]).strip()
    if not letter:
        raise LetterParseError(f"nothing follows the {LETTER_HEADING} heading")
    if any(_is_notes_heading(line) for line in letter.split("\n")):
        raise LetterParseError(f"a {NOTES_HEADING} heading follows the {LETTER_HEADING} heading")
    return letter


@dataclass(frozen=True)
class HeadingCheck:
    """Which required letter headings are present, and whether they are in order."""

    required: tuple[str, ...]
    missing: tuple[str, ...]
    in_order: bool

    @property
    def ok(self) -> bool:
        """True if every heading is present, in order."""
        return not self.missing and self.in_order


def check_letter_headings(letter: str, lens: Lens) -> HeadingCheck:
    """Check that the letter uses the required headings, each on its own line, in order.

    Args:
        letter: Output of ``extract_letter``.
        lens: The editor that wrote the letter (the author's-note editor has four headings).

    Returns:
        The check result; this function does not raise on a failed check.
    """
    required = REQUIRED_LETTER_HEADINGS[lens]
    stripped_lines = [line.strip() for line in letter.split("\n")]
    positions = [stripped_lines.index(heading) if heading in stripped_lines else None for heading in required]
    missing = tuple(heading for heading, position in zip(required, positions, strict=True) if position is None)
    found = [position for position in positions if position is not None]
    return HeadingCheck(required=required, missing=missing, in_order=found == sorted(found))


@dataclass(frozen=True)
class QuotationCheck:
    """One «quotation» from an editor response and whether the story contains it."""

    quotation: str
    verbatim: bool  # exact substring of the story
    verbatim_ignoring_whitespace: bool  # substring once all whitespace runs become one space


def _squash(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def check_quotations(response: str, story_text: str) -> list[QuotationCheck]:
    """Find every «guillemet quotation» and check whether it appears in the story.

    Args:
        response: Editor response or letter.
        story_text: The text the editor was shown (Part One and Part Two).

    Returns:
        One result per quotation, in order of appearance. Does not raise on a mismatch.
    """
    squashed_story = _squash(story_text)
    return [
        QuotationCheck(
            quotation=quotation,
            verbatim=quotation in story_text,
            verbatim_ignoring_whitespace=_squash(quotation) in squashed_story,
        )
        for quotation in _GUILLEMET_RE.findall(response)
    ]


@dataclass(frozen=True)
class LengthCheck:
    """Word count of a revision relative to its draft."""

    draft_words: int
    revision_words: int
    ratio: float
    within_tolerance: bool


# JD 2026-11-18: the letter-revision prompt now lets the author say briefly why no revision is
# needed instead of writing the draft. Such a statement is marked "declined" and kept out of the
# flattening measures. Two signs, either is enough: the answer is under half the draft's length
# (real revisions so far: 0.72x-1.73x), or it opens by declining. The first rule (under 30%) missed
# a 239-word Qwen note on a 791-word draft (reminder test, story 020 R3x).
DECLINED_MAX_LENGTH_SHARE = 0.5
DECLINE_OPENING = re.compile(
    r"^\W*(i (cannot|can't|can not|won't|will not|am unable to) (revise|rewrite|make)|"
    r"(no|none of the) (revisions?|changes) (are|is) (needed|necessary|required)|"
    r"(i (think|believe|feel) )?(the|my|this) draft (needs|requires) no (revisions?|changes))",
    re.IGNORECASE,
)


def is_declined_revision(draft: str, revision: str) -> bool:
    """True if the 'revision' is a note declining to revise (far shorter than the draft, or it says
    so at the start), not story text."""
    return word_count(revision) < DECLINED_MAX_LENGTH_SHARE * word_count(draft) or bool(DECLINE_OPENING.match(revision))


def check_revision_length(draft: str, revision: str, tolerance: float = LENGTH_TOLERANCE) -> LengthCheck:
    """Flag a revision whose word count is outside ±``tolerance`` of the draft's.

    Args:
        draft: The draft Part Two.
        revision: The revised Part Two.
        tolerance: Allowed relative difference.

    Returns:
        The check result; this function does not raise on a failed check.

    Raises:
        ValueError: If the draft is empty.
    """
    draft_words = word_count(draft)
    if draft_words == 0:
        raise ValueError("draft has no words")
    revision_words = word_count(revision)
    ratio = revision_words / draft_words
    deviation = abs(revision_words - draft_words) / draft_words  # isclose: exactly 10% must pass
    return LengthCheck(
        draft_words=draft_words,
        revision_words=revision_words,
        ratio=ratio,
        within_tolerance=deviation <= tolerance or math.isclose(deviation, tolerance),
    )
