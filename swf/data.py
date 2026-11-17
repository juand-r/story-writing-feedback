"""Load Tell Me A Story (TMAS) and split each story into Part One and a human Part Two.

Li et al. (arXiv:2605.27878v2), Appendix A, "Preprocessing", which this module follows
for whitespace and sentence boundaries:

    "strip leading and trailing whitespace, and normalize whitespace when
    constructing prefixes and continuations. [...] sentence boundaries are placed
    after terminal punctuation (., !, or ?, optionally followed by closing quotes
    or brackets) when followed by whitespace and an uppercase letter, quotation
    mark, opening parenthesis, or opening bracket."

Where this project departs from Li et al. (who cut at "the first c proportion of
sentences"), as approved by the researcher on 2026-11-17:

1. Paragraphs are kept. In TMAS each paragraph is one line, usually indented with
   spaces or tabs. The indent is removed and paragraphs are joined by
   ``PARAGRAPH_SEP``; one or more blank lines become one ``SECTION_SEP`` (authors use
   them as scene breaks). Inside a paragraph every run of whitespace becomes one space.
2. The cut targets a fraction of the story's *words* (``DEFAULT_TARGET_WORD_FRACTION``).
   It is made at a paragraph break if one lies within ``DEFAULT_PARAGRAPH_WINDOW`` of
   the target; otherwise at the nearest sentence boundary.
3. A cut is allowed only after terminal punctuation, outside any quotation, and not
   after a common abbreviation ("Mr.", "Dr.", a single initial). A paragraph break
   is not a candidate if the next line holds only punctuation (a stray quote mark or
   an ellipsis).
4. A paragraph end is always a sentence boundary when counting sentences, even
   without terminal punctuation (headers such as "[Mission Date 05.22.3025]").
5. Three stories contain non-story text. Each is fixed by an explicit, asserted edit
   in ``MANUAL_FIXES``; nothing else is altered.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from swf.types import Story

TMAS_SPLITS = ("train", "validation", "test")
DEFAULT_DATA_DIR = Path("data/tmas")
DEFAULT_TARGET_WORD_FRACTION = 0.4  # Part One target: 40% of the story's words
DEFAULT_PARAGRAPH_WINDOW = 0.05  # a paragraph cut may lie up to 5 percentage points from the target
CUT_PARAGRAPH = "paragraph"
CUT_SENTENCE = "sentence"

PARAGRAPH_SEP = "\n"
SECTION_SEP = "\n\n"

TERMINAL_PUNCT = ".!?"
CLOSERS = "”\"’')]"  # closing quotes or brackets that may follow terminal punctuation
OPENERS = "“\"‘'(["  # quotation marks / opening brackets that may start a sentence
ABBREVIATIONS = frozenset(
    {"Mr", "Mrs", "Ms", "Dr", "St", "Jr", "Sr", "Prof", "Capt", "Gen", "Col", "Lt", "Sgt", "Rev", "Mt", "vs", "etc"}
)
_ABBREVIATION_LOOKBACK = 20  # characters searched for the word before a final period

_TERMINAL_RE = re.compile(r"[" + re.escape(TERMINAL_PUNCT) + r"][" + re.escape(CLOSERS) + r"]*(?=\s)")
_SENTENCE_END_RE = re.compile(r"[" + re.escape(TERMINAL_PUNCT) + r"][" + re.escape(CLOSERS) + r"]*$")
_INLINE_WS_RE = re.compile(r"\s+")
_WORD_BEFORE_PERIOD_RE = re.compile(r"(\S+)\.$")


@dataclass(frozen=True)
class ManualFix:
    """One exact text edit applied to a raw TMAS story before normalization.

    Attributes:
        reason: Why the edit is needed, in plain words.
        apply: Function mapping the raw text to the fixed raw text. It raises if the
            text does not look as expected.
    """

    reason: str
    apply: Callable[[str], str]


def _keep_clean_copy_065(raw: str) -> str:
    marker = "Clean Copy:"
    if raw.count(marker) != 1:
        raise ValueError(f"train/example_065: expected exactly one {marker!r}")
    return raw.split(marker)[1]


def _drop_trailer_084(raw: str) -> str:
    trailer = "Date: 12.21.2023"
    if raw.count(trailer) != 1 or not raw.rstrip().endswith("Word count: 1793"):
        raise ValueError("train/example_084: expected one trailing 'Date: ... Word count: 1793' block")
    return raw[: raw.index(trailer)]


def _drop_wrapping_quotes_080(raw: str) -> str:
    stripped = raw.strip()
    if not (stripped.startswith('"') and stripped.endswith('"')):
        raise ValueError("train/example_080: expected the whole story to be wrapped in straight quotes")
    return stripped[1:-1]


MANUAL_FIXES: dict[str, ManualFix] = {
    "train/example_065": ManualFix(
        reason=(
            "The story appears twice: a draft, then 'Date: 12.15.2023 / Word count: 1178 / Clean Copy:' "
            "and a second copy. We keep the copy labelled 'Clean Copy' (1,178 words, matching the author's count)."
        ),
        apply=_keep_clean_copy_065,
    ),
    "train/example_084": ManualFix(
        reason="The story ends with the author's 'Date: 12.21.2023 / Word count: 1793' lines; they are removed.",
        apply=_drop_trailer_084,
    ),
    "train/example_080": ManualFix(
        reason="The whole story is wrapped in one pair of straight quotes (an export artifact); they are removed.",
        apply=_drop_wrapping_quotes_080,
    ),
}


def normalize_whitespace(raw: str) -> str:
    """Normalize whitespace while keeping paragraph and section breaks.

    Args:
        raw: Story text as stored in TMAS.

    Returns:
        Text with paragraphs joined by ``PARAGRAPH_SEP``, blank-line breaks collapsed
        to one ``SECTION_SEP``, single spaces inside paragraphs, and no leading or
        trailing whitespace.

    Raises:
        ValueError: If the text is empty after stripping.
    """
    pieces: list[str] = []
    pending_section_break = False
    for line in raw.split("\n"):
        paragraph = _INLINE_WS_RE.sub(" ", line).strip()
        if not paragraph:
            pending_section_break = bool(pieces)
            continue
        if pieces:
            pieces.append(SECTION_SEP if pending_section_break else PARAGRAPH_SEP)
        pieces.append(paragraph)
        pending_section_break = False
    if not pieces:
        raise ValueError("story text is empty after whitespace normalization")
    return "".join(pieces)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split normalized text into sentences with the Li et al. rule plus paragraph ends.

    Args:
        text: Output of ``normalize_whitespace``.

    Returns:
        (start, end) character offsets of each sentence in ``text``; sentences cover
        the text except for the whitespace between them.
    """
    spans: list[tuple[int, int]] = []
    offset = 0
    for paragraph in re.split(r"(\n+)", text):
        if paragraph.startswith("\n"):
            offset += len(paragraph)
            continue
        start = 0
        for match in _TERMINAL_RE.finditer(paragraph):
            end = match.end()
            next_char = paragraph[end + 1 : end + 2]  # inside a paragraph the whitespace is one space
            if next_char and (next_char.isupper() or next_char in OPENERS):
                spans.append((offset + start, offset + end))
                start = end + 1
        spans.append((offset + start, offset + len(paragraph)))
        offset += len(paragraph)
    return spans


def _inside_quotation(text: str, end: int) -> bool:
    """Return True if position ``end`` lies inside a quotation in its paragraph.

    Curly quotes are tracked by depth; straight double quotes by parity. A paragraph
    whose quotation is still open at its end counts as inside, because fiction
    convention leaves a quote open when speech continues into the next paragraph.
    """
    paragraph_start = text.rfind("\n", 0, end) + 1
    before = text[paragraph_start:end]
    curly_depth = before.count("“") - before.count("”")
    straight_open = before.count('"') % 2 == 1
    return curly_depth > 0 or straight_open


def _follows_abbreviation(text: str, end: int) -> bool:
    match = _WORD_BEFORE_PERIOD_RE.search(text[max(0, end - _ABBREVIATION_LOOKBACK) : end])
    if match is None:
        return False
    word = match.group(1).lstrip(OPENERS)
    is_initial = len(word) == 1 and word.isupper() and word != "I"  # "I." ends sentences
    return word in ABBREVIATIONS or is_initial


def is_safe_cut(text: str, end: int) -> bool:
    """Return True if Part One may end at offset ``end``.

    Args:
        text: Normalized story text.
        end: End offset of a sentence in ``text``.

    Returns:
        True if the text before ``end`` ends with terminal punctuation (optionally
        followed by closing quotes or brackets), the position is not inside a
        quotation, and the final period does not belong to an abbreviation.
    """
    ends_sentence = _SENTENCE_END_RE.search(text[:end]) is not None
    return ends_sentence and not _inside_quotation(text, end) and not _follows_abbreviation(text, end)


def _is_punctuation_only(line: str) -> bool:
    return not any(char.isalnum() for char in line)


@dataclass(frozen=True)
class CutInfo:
    """How a story was cut. ``Story`` has no fields for this yet (see the Track A report).

    Attributes:
        method: ``CUT_PARAGRAPH`` or ``CUT_SENTENCE``.
        part_one_word_fraction: Words in Part One divided by words in the story.
        n_words_total: Words in the normalized story.
    """

    method: str
    part_one_word_fraction: float
    n_words_total: int


@dataclass(frozen=True)
class Boundary:
    """A place where Part One may end."""

    n_sentences_before: int
    end: int  # end offset of Part One in the text
    start: int  # start offset of Part Two in the text
    word_fraction: float  # words before the boundary / words in the story
    is_paragraph_break: bool


def safe_boundaries(text: str, spans: list[tuple[int, int]]) -> list[Boundary]:
    """List every boundary between sentences where a cut is allowed.

    Args:
        text: Normalized story text.
        spans: Sentence spans from ``sentence_spans``.

    Returns:
        Boundaries in text order. A paragraph break followed by a punctuation-only
        line is left out.
    """
    n_words_total = len(text.split())
    words_before = 0
    boundaries: list[Boundary] = []
    for index in range(len(spans) - 1):
        end, start = spans[index][1], spans[index + 1][0]
        words_before += len(text[spans[index][0] : end].split())
        if not is_safe_cut(text, end):
            continue
        is_paragraph_break = "\n" in text[end:start]
        if is_paragraph_break and _is_punctuation_only(text[start:].split("\n", 1)[0]):
            continue
        boundaries.append(Boundary(index + 1, end, start, words_before / n_words_total, is_paragraph_break))
    return boundaries


def choose_cut(
    text: str, spans: list[tuple[int, int]], target_word_fraction: float, paragraph_window: float
) -> tuple[Boundary, str]:
    """Choose where Part One ends.

    The paragraph break closest to the target word fraction is used if it lies within
    ``target ± paragraph_window``. Otherwise the closest boundary of any kind is used.
    Ties go to the earlier boundary.

    Args:
        text: Normalized story text.
        spans: Sentence spans from ``sentence_spans``.
        target_word_fraction: Target fraction of the story's words in Part One.
        paragraph_window: Largest allowed distance between a paragraph cut and the target.

    Returns:
        The chosen boundary and the method (``CUT_PARAGRAPH`` or ``CUT_SENTENCE``).

    Raises:
        ValueError: If the target is out of range or there is no safe boundary.
    """
    if not 0.0 < target_word_fraction < 1.0:
        raise ValueError(f"target_word_fraction must be in (0, 1), got {target_word_fraction}")
    boundaries = safe_boundaries(text, spans)
    if not boundaries:
        raise ValueError("no safe sentence boundary to cut at")

    def distance(boundary: Boundary) -> float:
        return abs(boundary.word_fraction - target_word_fraction)

    paragraph_breaks = [b for b in boundaries if b.is_paragraph_break and distance(b) <= paragraph_window]
    if paragraph_breaks:
        return min(paragraph_breaks, key=distance), CUT_PARAGRAPH
    return min(boundaries, key=distance), CUT_SENTENCE


def split_story(
    key: str,
    writing_prompt: str,
    raw_text: str,
    target_word_fraction: float = DEFAULT_TARGET_WORD_FRACTION,
    paragraph_window: float = DEFAULT_PARAGRAPH_WINDOW,
) -> tuple[Story, CutInfo]:
    """Build a split ``Story`` from raw TMAS text, and describe the cut.

    Args:
        key: Story key, "<split>/<example_id>".
        writing_prompt: TMAS ``inputs`` field.
        raw_text: TMAS ``targets`` field, before any fix or normalization.
        target_word_fraction: Target fraction of words in Part One (stored as ``Story.prefix_fraction``).
        paragraph_window: Largest allowed distance between a paragraph cut and the target.

    Returns:
        The story and a description of its cut. ``part_one`` and ``human_part_two``
        carry no surrounding whitespace; ``part_separator`` returns the text between them.
    """
    fix = MANUAL_FIXES.get(key)
    text = normalize_whitespace(fix.apply(raw_text) if fix else raw_text)
    spans = sentence_spans(text)
    boundary, method = choose_cut(text, spans, target_word_fraction, paragraph_window)
    story = Story(
        key=key,
        writing_prompt=writing_prompt,
        full_text=text,
        part_one=text[: boundary.end],
        human_part_two=text[boundary.start :],
        prefix_fraction=target_word_fraction,
        n_sentences_part_one=boundary.n_sentences_before,
        n_sentences_total=len(spans),
    )
    return story, CutInfo(method, boundary.word_fraction, len(text.split()))


def part_separator(story: Story) -> str:
    """Return the whitespace between Part One and Part Two in ``full_text``."""
    return story.full_text[len(story.part_one) : len(story.full_text) - len(story.human_part_two)]


def load_tmas_with_cuts(
    splits: tuple[str, ...] = TMAS_SPLITS,
    target_word_fraction: float = DEFAULT_TARGET_WORD_FRACTION,
    paragraph_window: float = DEFAULT_PARAGRAPH_WINDOW,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> list[tuple[Story, CutInfo]]:
    """Load TMAS stories in file order, each with a description of its cut.

    Args:
        splits: Which TMAS splits to load.
        target_word_fraction: Target fraction of words in Part One.
        paragraph_window: Largest allowed distance between a paragraph cut and the target.
        data_dir: Directory with ``<split>.jsonl`` files.

    Returns:
        (story, cut) pairs keyed "<split>/<example_id>", in split order then file order.

    Raises:
        ValueError: On an unknown split or a duplicate story key.
    """
    loaded: list[tuple[Story, CutInfo]] = []
    seen: set[str] = set()
    for split in splits:
        if split not in TMAS_SPLITS:
            raise ValueError(f"unknown TMAS split {split!r}; expected one of {TMAS_SPLITS}")
        with open(data_dir / f"{split}.jsonl", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                key = f"{split}/{record['example_id']}"
                if key in seen:
                    raise ValueError(f"duplicate story key {key}")
                seen.add(key)
                loaded.append(
                    split_story(key, record["inputs"], record["targets"], target_word_fraction, paragraph_window)
                )
    return loaded


def load_tmas(
    splits: tuple[str, ...] = TMAS_SPLITS,
    target_word_fraction: float = DEFAULT_TARGET_WORD_FRACTION,
    paragraph_window: float = DEFAULT_PARAGRAPH_WINDOW,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> list[Story]:
    """Load TMAS stories in file order (see ``load_tmas_with_cuts``)."""
    return [story for story, _ in load_tmas_with_cuts(splits, target_word_fraction, paragraph_window, data_dir)]
