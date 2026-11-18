"""Prompt templates P0–P4, copied verbatim from ``initial-brainstorm.txt``, and template filling.

Every template below is a character-for-character copy of a passage in
``initial-brainstorm.txt`` (tests/test_prompts.py checks this). The labels in the
brainstorm ("P2.1. Craft editor.", "System:", "User:") are not part of the text
sent to a model.

Three gaps in the brainstorm are filled here, each behind a named constant:

* P1 says "the story below" but its user message has no story. ``P1_STORY_BLOCK``
  appends Part One and the draft to the P1 user message, reusing the labels of P3
  ("PART ONE (fixed):", "PART TWO (your draft):"). This is the only text not taken
  verbatim from a prompt; it is copied from P3's own labels.
* P2, P3 and P4 have no "System:"/"User:" split. They are sent as one user message
  with no system message (``EDITOR_AND_REVISION_SYSTEM``).
* The P2 wrapper's ``{lens}`` slot takes one of P2.1–P2.4 and its ``{letter}`` slot
  takes P2.5, except that the author's-note editor (P2.4) takes the letter variant
  headed "For author's note editor" in the brainstorm.

Revision prompts changed 2026-11-18 (JD; docs/observations.md): some authors returned the draft
unchanged. P3 and P4 above stay verbatim; the pipeline sends ``P3_SELF_REVISION_SENT`` and
``P4_EDITOR_LETTER_REVISION_SENT``, which add JD's sentences (``REAL_REVISION_SELF``,
``REAL_REVISION_LETTER``) right after "Write only the revised Part Two, as it would appear on the
page." The same P4 text is used for the matched and the mismatched letter, so the two letter
conditions still differ only in the letter.

Optional (off by default; JD 2026-11-17): the craft, creativity and meaning editors
can also be given the author's note. The brainstorm has no text for this, so they
get ``AUTHOR_NOTE_BLOCK``, the exact opening of P2.4 that introduces the note,
placed before their own instructions. Their instructions are unchanged and do not
mention the note.
"""

# ruff: noqa: E501  (verbatim prompt text keeps the brainstorm's long lines)

import re
from dataclasses import dataclass
from enum import StrEnum

P0_SYSTEM = """You are a fiction writer. Continue the story naturally in the same style and voice. Write only story text – no commentary, no meta-discussion, no preamble, no quotation marks around your continuation."""

P0_USER = """Continue this story to its conclusion in approximately {n_words} words. Maintain the same tone, style, and narrative voice throughout. Do not summarize or describe what happens – write the actual story text as it would appear on the page.

STORY SO FAR:
{story_so_far}"""

P1_SYSTEM = """You wrote Part Two of the story below, continuing an opening (Part One) written by someone else. Your draft is about to go to an editor."""

P1_USER = """Before the draft goes to your editor, write a short note to accompany it. Use exactly these headings, in this order. No more than 250 words in total.

## What the story is about
## What I was trying to do
Three specific aims for your part of the story, numbered 1 to 3.
## The passage that matters most
Quote it exactly, and say why it matters.
## What I'm least sure about
## What I'd like you to look at"""

P2_WRAPPER = """You are a fiction editor at a literary magazine. You are working on a story written in two parts by different hands. Part One is fixed and will not be revised. Part Two is a draft by an author who will revise it in response to your letter.

Ground rules:
- When you refer to the story, quote it exactly, inside «guillemets». Never paraphrase a passage and present it as a quotation.
- Do not write sentences of fiction for the author, and do not offer replacement wording. Describe what a revision should achieve; the writing is the author's.
- Your reading should take in the whole story, but you may request revisions only to Part Two.

PART ONE (fixed):
{prefix}

PART TWO (draft):
{draft}

{lens}

{letter}"""

P2_1_CRAFT_LENS = """Read the whole story twice. Then, under the heading NOTES, work through the following stages in order, writing each under its own heading. The author will not see your notes. No more than 1,200 words of notes.

1. OVERVIEW (no more than 120 words). Summarize what happens in the story, and identify its genre, its point of view, and its narrative tense.

2. CRAFT PASS. Choose five passages from across the story and quote each exactly (no more than 30 words each). For each, say what the passage shows about the story's answer to one of the following questions, using each question once:
- Language Proficiency & Literary Devices: Does the story make sophisticated use of idiom or metaphor or literary allusion?
- Narrative Ending: Does the end of the story feel natural and earned, as opposed to arbitrary or abrupt?
- Scene vs Exposition: Does the story display awareness and insight into the balance between scene and summary/exposition?
- World Building and Setting: Does the writer make the fictional world believable at the sensory level?
- Character Development: Does each character in the story feel developed at the appropriate complexity level, ensuring that no character feels like they are present simply to satisfy a plot requirement?
At least two of the passages should come from places where the craft is weakest.

3. INTERIM ASSESSMENT (no more than 120 words). Summarize the main strengths and weaknesses of the draft as they stand.

4. SECOND PASS. Choose three further passages, including at least one from a part of the story you have not yet discussed, and assess them as in stage 2, against any of the questions. Then give your overall assessment of Part Two (no more than 150 words).

5. PRIORITIES. Note where Part Two most needs work, and where it is already working."""

P2_2_CREATIVITY_LENS = """Read the whole story twice. Then, under the heading NOTES, work through the following stages in order, writing each under its own heading. The author will not see your notes. No more than 1,200 words of notes.

1. OVERVIEW (no more than 120 words). Summarize what happens in the story, and identify which of its elements are most familiar from other fiction.

2. ORIGINALITY PASS. Choose five passages from across the story and quote each exactly (no more than 30 words each). For each, say what the passage shows about the story's answer to one of the following questions, using each question at least once:
- Originality in Theme and Content: Will an average reader of this story obtain a unique and original idea from reading it?
- Originality in Thought: Is the story an original piece of writing without any cliches?
- Originality in Form & Structure: Does the story show originality in its form?
At least two of the passages should come from places where the writing is most conventional.

3. INTERIM ASSESSMENT (no more than 120 words). Summarize where the draft is most and least original as it stands.

4. SECOND PASS. Choose three further passages, including at least one from a part of the story you have not yet discussed, and assess them as in stage 2, against any of the questions. Then give your overall assessment of the originality of Part Two (no more than 150 words).

5. PRIORITIES. Note where Part Two most needs to become more original, and where it already is."""

P2_3_HERMENEUTIC_LENS = """Read the whole story twice. Then, under the heading NOTES, work through the following stages in order, writing each under its own heading. The author will not see your notes. No more than 1,200 words of notes.

1. FIRST WHOLE (no more than 120 words). State your provisional understanding of the story as a whole: what it is about, what is at stake in it, and what kind of story it takes itself to be. Treat this as a hypothesis to be tested, not a verdict.

2. PARTS AGAINST THE WHOLE. Choose five passages from across the story and quote each exactly (no more than 30 words each). For each, say whether it confirms your provisional understanding, complicates it, or fails to fit it. At least two of the passages should be ones that fail to fit. Do not assume that a passage which fails to fit is a flaw; ask what the story would mean if that passage were central rather than incidental.

3. REVISED WHOLE (no more than 120 words). Restate your understanding of the story in light of stage 2. Say what changed from stage 1, and which passages forced the change.

4. SECOND CIRCUIT. Choose three further passages, including at least one from a part of the story you have not yet discussed, and test them against your revised understanding as in stage 2. Then state your reading of the story (no more than 150 words).

5. THE STORY AGAINST ITS READING. Note where Part Two does not yet realize the reading you have arrived at, and where it already does."""

P2_4_AUTHOR_NOTE_LENS = """The author of Part Two has sent this note with the draft:

<author_note>
{author_note}
</author_note>


Read the author's note, then read the whole story twice. Then, under the heading NOTES, work through the following stages in order, writing each under its own heading. The author will not see your notes. No more than 1,200 words of notes.

1. THE AUTHOR'S AIMS (no more than 120 words). Restate the three aims in the author's note in your own words, and say what the story would have to do to achieve each.

2. AIMS AGAINST THE TEXT. Choose five passages from across the story and quote each exactly (no more than 30 words each). For each, say which of the author's aims it bears on, and whether it serves that aim, works against it, or does neither. At least two of the passages should come from places where the story falls short of an aim.

3. INTERIM ASSESSMENT (no more than 120 words). Summarize how close the draft comes to each of the author's aims as it stands.

4. SECOND PASS. Choose three further passages, including at least one from a part of the story you have not yet discussed, and assess them as in stage 2. Then give your overall assessment of how close Part Two comes to what the author says it is trying to do (no more than 150 words).

5. PRIORITIES. Note where Part Two falls furthest short of the author's aims, and where it already achieves them."""

P2_5_LETTER = """When you have finished your notes, write your letter to the author under the heading LETTER. The author will see this letter and nothing else from you. Use exactly the headings below, in this order. No more than 600 words in total.

## 1. My reading
What you take the story, Parts One and Two together, to be doing. (No more than 150 words.)

## 2. What to keep
Up to three passages from Part Two that the revision should protect, each quoted exactly, with one sentence on why.

## 3. Revisions
Exactly four, most important first. For each, give:
- Where: a passage from Part Two, quoted exactly (no more than 25 words), or GLOBAL.
- What isn't working yet, in light of your reading.
- What the revision should achieve: described, not drafted."""

P2_5_LETTER_AUTHOR_NOTE_EDITOR = """When you have finished your notes, write your letter to the author under the heading LETTER. The author will see this letter and nothing else from you. Use exactly the headings below, in this order. No more than 750 words in total.

## 1. My reading
What you take the story, Parts One and Two together, to be doing. (No more than 150 words.)

## 2. Your aims and my reading
Your note lists three aims. Take each in turn. Begin with one label, then explain in no more than two sentences:
CONCUR — the story does what you say it does.
NOT YET — the story is trying to do what you say, but does not yet do it.
EXTEND — the story does what you say, and also something further that matters.
DIVERGE — the story is doing something other than what you say.

## 3. What to keep
Up to three passages from Part Two that the revision should protect, each quoted exactly, with one sentence on why.

## 4. Revisions
Exactly four, most important first. For each, give:
- Where: a passage from Part Two, quoted exactly (no more than 25 words), or GLOBAL.
- What isn't working yet, in light of your reading.
- What the revision should achieve: described, not drafted."""

P3_SELF_REVISION = """Below are the story's fixed opening (Part One), your draft continuation (Part Two), and the note you wrote to accompany the draft.

Revise Part Two. You are the author: reread Part Two and your note, and revise Part Two in whatever ways you judge will improve it. Do not reproduce Part One. Your revised Part Two should be approximately {n_draft_words} words (no more than 10% longer or shorter). Write only the revised Part Two, as it would appear on the page.

PART ONE (fixed):
{prefix}

PART TWO (your draft):
{draft}

YOUR NOTE TO THE EDITOR:
{author_note}"""

P4_EDITOR_LETTER_REVISION = """Below are the story's fixed opening (Part One), your draft continuation (Part Two), and your editor's letter.

Revise Part Two. You are the author: act on the suggestions you find persuasive, and set aside any you do not. Do not reproduce Part One. Your revised Part Two should be approximately {n_draft_words} words (no more than 10% longer or shorter). Write only the revised Part Two, as it would appear on the page.

PART ONE (fixed):
{prefix}

PART TWO (your draft):
{draft}

EDITOR'S LETTER:
{editor_letter}"""

# JD 2026-11-18: added to the revision prompts (not in the brainstorm). Self-revision: the sentence
# Claude suggested; letter revision: that sentence plus JD's own second sentence (JD's wording; the
# final period added).
REAL_REVISION_SELF = "Make real revisions; do not return the draft unchanged."
REAL_REVISION_LETTER = (
    "Make real revisions; do not return the draft unchanged. If you *really* think your draft needs no "
    "revisions, please say so briefly and why, rather than writing the draft."
)
REVISION_INSTRUCTION_END = "Write only the revised Part Two, as it would appear on the page."


def _add_after_instructions(template: str, addition: str) -> str:
    """Insert ``addition`` after the revision instructions' last sentence (which must occur once)."""
    if template.count(REVISION_INSTRUCTION_END) != 1:
        raise ValueError("revision template must contain the instruction end exactly once")
    return template.replace(REVISION_INSTRUCTION_END, f"{REVISION_INSTRUCTION_END} {addition}")


P3_SELF_REVISION_SENT = _add_after_instructions(P3_SELF_REVISION, REAL_REVISION_SELF)
P4_EDITOR_LETTER_REVISION_SENT = _add_after_instructions(P4_EDITOR_LETTER_REVISION, REAL_REVISION_LETTER)

# Diagnosis option (2026-11-18; JD agreed to test it on Qwen and Gemma): the same request repeated at
# the very end of the prompt, after the note or letter, right before the model starts writing.
END_REMINDER_SELF = f"Now write your revised Part Two. {REAL_REVISION_SELF}"
END_REMINDER_LETTER = f"Now write your revised Part Two. {REAL_REVISION_LETTER}"

# Not in the brainstorm's P1. Labels copied from P3 so that P1 can show the story "below".
P1_STORY_BLOCK = """PART ONE (fixed):
{prefix}

PART TWO (your draft):
{draft}"""
P1_STORY_BLOCK_SEPARATOR = "\n\n"

# The brainstorm gives P2, P3 and P4 no system message.
EDITOR_AND_REVISION_SYSTEM: str | None = None

_PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)\}")


class Lens(StrEnum):
    """The four editors. The value is used in request ids and stage names."""

    CRAFT = "craft"
    CREATIVITY = "creativity"
    HERMENEUTIC = "hermeneutic"
    AUTHOR_NOTE = "author_note"


# The opening of P2.4 that introduces the note (verbatim, including its blank lines).
# Given to the other editors only when they are set to see the author's note.
AUTHOR_NOTE_BLOCK = P2_4_AUTHOR_NOTE_LENS[: P2_4_AUTHOR_NOTE_LENS.index("Read the author's note")]

LENS_TEMPLATES: dict[Lens, str] = {
    Lens.CRAFT: P2_1_CRAFT_LENS,
    Lens.CREATIVITY: P2_2_CREATIVITY_LENS,
    Lens.HERMENEUTIC: P2_3_HERMENEUTIC_LENS,
    Lens.AUTHOR_NOTE: P2_4_AUTHOR_NOTE_LENS,
}
LETTER_TEMPLATES: dict[Lens, str] = {
    Lens.CRAFT: P2_5_LETTER,
    Lens.CREATIVITY: P2_5_LETTER,
    Lens.HERMENEUTIC: P2_5_LETTER,
    Lens.AUTHOR_NOTE: P2_5_LETTER_AUTHOR_NOTE_EDITOR,
}


@dataclass(frozen=True)
class Prompt:
    """A filled prompt: an optional system message and a user message."""

    system: str | None
    user: str


def placeholders(template: str) -> set[str]:
    """Return the names of the ``{placeholder}`` slots in a template."""
    return set(_PLACEHOLDER_RE.findall(template))


def fill(template: str, **values: str | int) -> str:
    """Fill every placeholder of a template in one pass.

    Values are inserted literally: braces inside a value (for example in a story)
    are never treated as placeholders.

    Args:
        template: Template text with ``{name}`` slots.
        **values: One value per slot.

    Returns:
        The filled text.

    Raises:
        ValueError: If a slot has no value or a value has no slot.
    """
    expected = placeholders(template)
    missing = expected - values.keys()
    unknown = values.keys() - expected
    if missing or unknown:
        raise ValueError(f"template slots {sorted(expected)}; missing {sorted(missing)}, unknown {sorted(unknown)}")
    return _PLACEHOLDER_RE.sub(lambda match: str(values[match.group(1)]), template)


def continuation_prompt(story_so_far: str, n_words: int) -> Prompt:
    """P0: continue Part One. ``n_words`` is the word count of the human Part Two."""
    return Prompt(system=P0_SYSTEM, user=fill(P0_USER, n_words=n_words, story_so_far=story_so_far))


def author_note_prompt(prefix: str, draft: str) -> Prompt:
    """P1: the author's note, with the story appended to the user message (see module docstring)."""
    story = fill(P1_STORY_BLOCK, prefix=prefix, draft=draft)
    return Prompt(system=P1_SYSTEM, user=P1_USER + P1_STORY_BLOCK_SEPARATOR + story)


def editor_prompt(lens: Lens, prefix: str, draft: str, author_note: str | None = None) -> Prompt:
    """P2 wrapper filled with one lens (P2.1–P2.4) and its letter instructions.

    Args:
        lens: Which editor.
        prefix: Part One.
        draft: The model's Part Two.
        author_note: The P1 output. Required for ``Lens.AUTHOR_NOTE``. For the other
            lenses it is optional: if given, ``AUTHOR_NOTE_BLOCK`` (P2.4's opening) is
            placed before the lens instructions.

    Returns:
        The filled prompt.

    Raises:
        ValueError: If ``lens`` is ``Lens.AUTHOR_NOTE`` and ``author_note`` is missing.
    """
    if lens is Lens.AUTHOR_NOTE:
        if author_note is None:
            raise ValueError(f"author_note is required for lens {Lens.AUTHOR_NOTE.value}")
        lens_text = fill(LENS_TEMPLATES[lens], author_note=author_note)
    elif author_note is not None:
        lens_text = fill(AUTHOR_NOTE_BLOCK, author_note=author_note) + fill(LENS_TEMPLATES[lens])
    else:
        lens_text = fill(LENS_TEMPLATES[lens])
    user = fill(P2_WRAPPER, prefix=prefix, draft=draft, lens=lens_text, letter=LETTER_TEMPLATES[lens])
    return Prompt(system=EDITOR_AND_REVISION_SYSTEM, user=user)


def self_revision_prompt(
    prefix: str, draft: str, author_note: str, n_draft_words: int, reminder_at_end: bool = False
) -> Prompt:
    """P3: the author revises Part Two with only its own note (optionally ending with END_REMINDER_SELF)."""
    user = fill(P3_SELF_REVISION_SENT, n_draft_words=n_draft_words, prefix=prefix, draft=draft, author_note=author_note)
    if reminder_at_end:
        user = f"{user}\n\n{END_REMINDER_SELF}"
    return Prompt(system=EDITOR_AND_REVISION_SYSTEM, user=user)


def letter_revision_prompt(
    prefix: str, draft: str, editor_letter: str, n_draft_words: int, reminder_at_end: bool = False
) -> Prompt:
    """P4: the author revises Part Two after reading one editor's letter (optionally ending with
    END_REMINDER_LETTER)."""
    user = fill(
        P4_EDITOR_LETTER_REVISION_SENT,
        n_draft_words=n_draft_words,
        prefix=prefix,
        draft=draft,
        editor_letter=editor_letter,
    )
    if reminder_at_end:
        user = f"{user}\n\n{END_REMINDER_LETTER}"
    return Prompt(system=EDITOR_AND_REVISION_SYSTEM, user=user)
