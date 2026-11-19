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
  opening (``swf.checks.opens_with_remark``), or a paragraph that names "Part One" or "Part Two", or
  one that mentions the editor's letter / editorial feedback / the instructions in the first person
  ("I will revise ..."); a separator line ("***") between such remarks and the story goes too.
- End: within the last four paragraphs, find the first that opens like a closing remark ("In this
  revised version", "I made the following", "These revisions", "The editor's letter suggests ...",
  a moral such as "The story of X is one of hope ...") or talks about the task as above; remove it
  and everything after it if everything after it is also a remark or a bullet list.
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
    r"\b(i|i've|i’ve|i have) (made|added|removed|cut|kept|tried|aimed|focused|revised|changed)\b",
    re.IGNORECASE,
)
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
    if TASK_NAME.search(paragraph):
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
    # A first paragraph whose first line is a label but which continues with story text: drop the line.
    first_lines = paragraphs[0].strip().split("\n", 1)
    if len(first_lines) == 2 and opens_with_remark(first_lines[0]) and not _is_task_remark(first_lines[1]):
        removed_start.append(first_lines[0].strip())
        paragraphs[0] = first_lines[1].strip()
    while len(paragraphs) > 1 and (
        _is_task_remark(paragraphs[0]) or (removed_start and NO_LETTERS.match(paragraphs[0]))
    ):
        removed_start.append(paragraphs.pop(0))
    removed_end: list[str] = []
    start_of_tail = max(1, len(paragraphs) - MAX_TAIL_PARAGRAPHS)
    for i in range(start_of_tail, len(paragraphs)):
        starts_closing = _is_closing_remark(paragraphs[i]) or _is_task_remark(paragraphs[i])
        if starts_closing and all(_is_closing_material(p) for p in paragraphs[i + 1 :]):
            removed_end = paragraphs[i:]
            paragraphs = paragraphs[:i]
            break
    if not removed_start and not removed_end:
        return Cleaned(text=text)
    return Cleaned(text="\n\n".join(paragraphs), removed_start=removed_start, removed_end=removed_end)
