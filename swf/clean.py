"""Remove an author's remarks around the story text of a draft or revision (JD 2026-11-18).

Some authors (mostly Llama-3.1-8B) wrap their revision in remarks the prompts forbid: a label or a
sentence before the story ("Revised Part Two:", "Here's the revised Part Two, incorporating the
editor's suggestions:") and comments after it ("In this revised version, I've ...", "I made the
following changes:" plus a bullet list). The flattening measures must see only story text.

This is a separate step: the result store keeps the author's response unchanged; ``clean_story``
returns the cleaned text together with exactly what it removed, so every removal can be read.

Rules (deliberately conservative; only whole paragraphs at the very start or end are removed, and
never all of them):
- Start: remove leading paragraphs while each one is a remark about the task: a label or remark
  opening (``swf.checks.opens_with_remark``), or a paragraph that names "Part One" or "Part Two" and
  also speaks in the first person, talks about the task, or is a short label, or
  one that mentions the editor's letter / editorial feedback / the instructions in the first person
  ("I will revise ..."); a separator line ("***") between such remarks and the story goes too.
  If remarks were removed and every following paragraph up to a separator line still talks about the
  task (names the editor, the letter, the draft, Part One/Two, the prompt, revising, the word count,
  feedback or instructions), that planning and the separator go too (Qwen thinks aloud for many
  paragraphs before "***"; found by hand 2026-11-18, full-validation example_041 R4x).
- End: within the last four paragraphs, find the first that opens like a closing remark ("In this
  revised version", "I made the following", "These revisions", "The editor's letter suggests ...",
  a moral such as "The story of X is one of hope ...") or talks about the task as above; remove it
  and everything after it if everything after it is also a remark or a bullet list; a separator line
  ("---") just before it goes too (Opus full-validation 028 R2x, 030 R4x; found by hand 2026-11-18).
A paragraph whose first line is a label but which continues with story text keeps its story text.
"""

import re
from dataclasses import dataclass, field

from swf.checks import REMARK_CLOSING, opens_with_remark

PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
TASK_NAME = re.compile(r"\bpart (one|two)\b", re.IGNORECASE)
# Talk about the editing task; counts only together with a first-person word (I, my, ...).
EDITOR_LETTER = re.compile(
    r"\b(editor[’']?s? (letter|suggestions?|feedback|notes?)|editorial (letter|suggestions?|feedback|notes?)|"
    r"the (instructions?|feedback|source material))\b",
    re.IGNORECASE,
)
NO_LETTERS = re.compile(r"^[^A-Za-z]*$")  # separators such as "***" or "---"
STORY_MORAL = re.compile(r"^\W*(this|the) story (of [^.]{1,80} )?is (one of|a story|about|a reminder)\b", re.IGNORECASE)
FIRST_PERSON = re.compile(r"\b(i|i'll|i’ll|i've|i’ve|i'm|i’m|my|me)\b", re.IGNORECASE)
CLOSING_FOLLOW_UP = re.compile(
    r"^\W*(these|this|the) (revisions?|changes|edits)\b|^\W*overall\b|"
    r"\b(i|i've|i’ve|i have) (also |further )?(made|added|removed|cut|kept|tried|aimed|focused|revised|changed)\b|"
    # "I've also slowed ...", "Finally, I've ended ..." (Llama +note 010 R4x+note, found by hand 2026-11-19)
    r"\b(i've|i’ve|i have) (also |further )?\w+ed\b|^\W*(finally|lastly|additionally|also),? i\b|"
    # advice to the writer: "By making these revisions, you can ..." (Llama 032 R2x, 2026-11-19)
    r"\b(by making|with) these (revisions|changes)\b",
    re.IGNORECASE,
)
# Any mention of the writing task, used only for planning paragraphs that precede a separator line.
TASK_TALK = re.compile(
    r"\b(editor|editorial|letter|draft|part (one|two)|prompt|revis\w*|word count|feedback|instructions?)\b",
    re.IGNORECASE,
)
MAX_PLANNING_PARAGRAPHS = 20
# The author started over: a "Revised Part Two:" label, or a paragraph that ends by announcing the revised
# version, after which the story is written again. Only the text after the last such marker is the
# revision (Llama +note 010 R2x+note, 028 R3x+note; found by the data validator, checked by hand 2026-11-19).
RESTART_MARKER = re.compile(
    r"(here(['’]s| is) (the|my) revised (version|part two)|^revised part two)\W*$", re.IGNORECASE
)
MAX_LABEL_WORDS = 12  # a paragraph this short that names Part One/Two is a label ("Revised Part Two:")
BULLET_LINE = re.compile(r"^\s*([-*•]|\d+[.)])\s+")
MAX_TAIL_PARAGRAPHS = 4


@dataclass
class Cleaned:
    """The story text, and what was removed before and after it (empty lists when nothing was)."""

    text: str
    removed_start: list[str] = field(default_factory=list)
    removed_end: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.removed_start or self.removed_end)


def _is_bullet_list(paragraph: str) -> bool:
    lines = [line for line in paragraph.splitlines() if line.strip()]
    return bool(lines) and all(BULLET_LINE.match(line) for line in lines)


def _is_task_remark(paragraph: str) -> bool:
    """A paragraph that talks about the writing task rather than telling the story."""
    if opens_with_remark(paragraph):
        return True
    if TASK_NAME.search(paragraph) and (
        FIRST_PERSON.search(paragraph)
        or len(paragraph.split()) <= MAX_LABEL_WORDS
        or TASK_TALK.search(TASK_NAME.sub("", paragraph))
    ):
        # Naming Part One/Two alone is not enough: a story paragraph can slip ("In Part One, she had
        # ..."; Llama full-validation example_000 R4, found by hand 2026-11-18).
        return True
    return bool(EDITOR_LETTER.search(paragraph) and FIRST_PERSON.search(paragraph))


def _is_closing_remark(paragraph: str) -> bool:
    plain = paragraph.strip().strip("*_#>[]( ").strip()
    return bool(REMARK_CLOSING.match(plain) or STORY_MORAL.match(plain))


def _is_closing_material(paragraph: str) -> bool:
    """What may follow a closing remark: more remarks, bullet lists, or comments on the revision."""
    return (
        _is_closing_remark(paragraph)
        or _is_bullet_list(paragraph)
        or bool(CLOSING_FOLLOW_UP.search(paragraph))
        or _is_task_remark(paragraph)
    )


def clean_story(text: str) -> Cleaned:
    """Remove task remarks at the start and end of a draft or revision; see the module docstring."""
    paragraphs = [p for p in PARAGRAPH_SPLIT.split(text.strip()) if p.strip()]
    if not paragraphs:
        return Cleaned(text=text)
    removed_start: list[str] = []
    restarts = [i for i in range(1, len(paragraphs) - 1) if RESTART_MARKER.search(paragraphs[i].strip().strip("*_#"))]
    if restarts:
        removed_start.extend(paragraphs[: restarts[-1] + 1])
        paragraphs = paragraphs[restarts[-1] + 1 :]
    # A first paragraph whose first line is a label but which continues with story text: drop the line.
    first_lines = paragraphs[0].strip().split("\n", 1)
    if len(first_lines) == 2 and opens_with_remark(first_lines[0]) and not _is_task_remark(first_lines[1]):
        removed_start.append(first_lines[0].strip())
        paragraphs[0] = first_lines[1].strip()
    while len(paragraphs) > 1 and (
        _is_task_remark(paragraphs[0])
        # After a removed remark: a separator line, or the list of changes that goes with the remark
        # (Opus +note 024 R3x+note, 026 R3x+note; found by hand 2026-11-19).
        or (removed_start and (NO_LETTERS.match(paragraphs[0]) or _is_bullet_list(paragraphs[0])))
        # After a removed remark: a paragraph about the editor's letter, even without "I"
        # (Llama +note 006 R2x+note; found by hand 2026-11-19).
        or (removed_start and EDITOR_LETTER.search(paragraphs[0]))
    ):
        removed_start.append(paragraphs.pop(0))
    if removed_start:
        for j, paragraph in enumerate(paragraphs[: min(MAX_PLANNING_PARAGRAPHS, len(paragraphs) - 1)]):
            # The planning ends at a separator line or at a short label ("Here is the revised Part Two:";
            # Gemma +note 045 R4x+note, found by hand 2026-11-19).
            is_label = len(paragraph.split()) <= MAX_LABEL_WORDS and opens_with_remark(paragraph)
            if NO_LETTERS.match(paragraph) or is_label:
                removed_start.extend(paragraphs[: j + 1])
                paragraphs = paragraphs[j + 1 :]
                break
            if not TASK_TALK.search(paragraph):
                break
    removed_end: list[str] = []
    start_of_tail = max(1, len(paragraphs) - MAX_TAIL_PARAGRAPHS)
    for i in range(start_of_tail, len(paragraphs)):
        starts_closing = _is_closing_remark(paragraphs[i]) or _is_task_remark(paragraphs[i])
        if starts_closing and all(_is_closing_material(p) for p in paragraphs[i + 1 :]):
            # Extend back over earlier closing remarks and their bullet lists (a block can be longer than
            # the tail window: Llama full-validation 033 R1), then over a separator line before it.
            while i > 1 and (
                _is_closing_remark(paragraphs[i - 1])
                or _is_task_remark(paragraphs[i - 1])
                or _is_bullet_list(paragraphs[i - 1])
            ):
                i -= 1
            while i > 1 and NO_LETTERS.match(paragraphs[i - 1]):  # a separator line before the closing block
                i -= 1
            removed_end = paragraphs[i:]
            paragraphs = paragraphs[:i]
            break
    if not removed_start and not removed_end:
        return Cleaned(text=text)
    return Cleaned(text="\n\n".join(paragraphs), removed_start=removed_start, removed_end=removed_end)
