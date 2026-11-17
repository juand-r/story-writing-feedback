# Data and prompt decisions

Choices made when turning TMAS stories and the brainstorm prompts into model
inputs. Append new entries with a date; do not rewrite old ones. Code:
`swf/data.py`, `swf/prompts.py`.

## 2026-11-17 — story text

**Whitespace.** Each TMAS paragraph is one line, usually indented with 8
spaces or a tab. We remove the indent and join paragraphs with one newline.
Blank lines (in 29 stories, often scene breaks) become one blank line. Inside a
paragraph every run of spaces becomes one space (Li et al., Appendix A:
"normalize whitespace"). Two known side effects, left uncorrected:
- train/example_014 has "for our flight.[59 spaces]The flight is nine hours
  long"; the spaces may have been a paragraph break and become one space.
- train/example_077 has "F        rench windows", which becomes "F rench".

**Sentence boundaries.** Li et al. (Appendix A) state their rule: a boundary
follows `.`, `!` or `?` (optionally followed by closing quotes or brackets)
when whitespace and then an uppercase letter, quotation mark, opening
parenthesis or opening bracket follow. We implement that rule directly. We also
treat the end of a paragraph as a sentence boundary, so a header line such as
"[Mission Date 05.22.3025]" stands alone.

**Text removed from three stories** (`MANUAL_FIXES` in `swf/data.py`; each fix
raises an error if the text is not exactly as expected). Checked by reading
the raw data:
- train/example_065 contains a draft, then "Date: 12.15.2023 / Word count:
  1178 / Clean Copy:" and the story again. We keep the Clean Copy (1,178
  words, matching the author's own count).
- train/example_084 ends with "Date: 12.21.2023 / Word count: 1793". Removed.
- train/example_080 is wrapped in one pair of straight double quotes. Removed.

**Where Part One ends** (rule decided by JD 2026-11-17; see
`docs/framework.md` section 2). Result over all 230 stories: 226 cut at a
paragraph break, 4 at a sentence break (train/example_040, train/example_119,
validation/example_002, test/example_004). Share of words in Part One: minimum
0.352, median 0.401, maximum 0.446. A cut is also refused inside an open
quotation and right after an abbreviation such as "Dr." or a single initial.

| | min | 25th pct | median | 75th pct | max |
|---|---|---|---|---|---|
| Part One words | 202 | 414 | 561 | 748 | 1,139 |
| Part Two words | 345 | 612 | 832 | 1,134 | 1,685 |

**Known approximations.** 68 paragraphs contain an odd number of straight
double quotes, so the open-quotation check is approximate for them. One line
in train/example_039 is broken mid-sentence in the source and is treated as a
paragraph break.

**To do before computing measures.** Human Part Two separates paragraphs with
one newline; models will often use a blank line. The measures split text into
sentences, so this should not matter, but it must be normalized the same way
for both before any style comparison.

## 2026-11-17 — prompts

All prompt text is copied verbatim from `initial-brainstorm.txt`; a test
checks this. Readings chosen where the brainstorm is not explicit:

1. **P1 (author's note) contains no story.** Its system message refers to "the
   story below", but the user message has no story placeholder. Current code
   appends Part One and the draft after P1's text, labelled as in P3 ("PART ONE
   (fixed):", "PART TWO (your draft):"). This is the only prompt text not taken
   from P1 itself. The alternative is to send P1 as a second turn of the P0
   conversation. **Open for JD.**
2. **P2, P3 and P4 have no system/user split.** Each is sent as a single user
   message with no system message.
3. **The P2 wrapper.** `{lens}` takes one of P2.1–P2.4 (with `{author_note}`
   filled for P2.4). `{letter}` takes P2.5, except for the author's-note
   editor, which takes its own letter variant (750 words, four headings).
4. The brainstorm uses straight apostrophes inside the prompts and curly ones
   in its labels; each is kept as written.

## 2026-11-17 — author's note for the other editors (option, off by default)

JD asked for a switch that also gives the author's note to the craft, creativity
and meaning editors. Default: off, as in the brainstorm (only the author's-aims
editor, P2.4, sees the note). Turn it on with the command-line flag
`--editors-see-author-note` or the config key `editors_see_author_note = true`.

- **Text used.** The brainstorm has no wording for this case. These editors get the
  exact opening of P2.4 that introduces the note ("The author of Part Two has sent
  this note with the draft:" followed by the note in `<author_note>` tags), placed
  before their own instructions, which are unchanged and do not mention the note.
- **Stage names.** With the switch on, the three editors and the revisions that use
  their letters get a `+note` suffix (e.g. `E_craft+note`, `R2+note`, `R2x+note`).
  Drafts, author's notes, R1, the author's-aims editor and R5/R5x keep their names,
  so both conditions can share one store and are compared on the same drafts.

## 2026-11-17 — donors for the mismatched-letter control

Decided by JD: **sampling without replacement, excluding the story's own writing
prompt group.** Every story gets one donor story (all four of the donor's
letters), every story is a donor exactly once, and no story gets letters from a
story written to the same prompt. Code: `swf/donors.py` (dataset-independent:
it takes any story -> group mapping, or none, in which case only the story
itself is excluded). Config key: `donor_seed`, and `donor_groups_path` pointing
to the group file.

**TMAS prompt groups** (`annotations/tmas_prompt_groups.csv`). Labelled by hand
by reading all 230 writing prompts. TMAS stories come in blocks of 3–11 stories
written to the same prompt; each block is a group. Judgment calls:
- Stories were assigned by content, not position: test/example_035 is a
  "facade" story inside the "haunted" block; train/example_068 is a "revenge"
  story after the "something goes missing" block.
- Borderline stories joined the nearest group (the cautious choice, since it
  excludes more donors): validation/example_036 (identity, social gathering) and
  validation/example_039 (secret revealed at a conference) -> secret revealed at a
  gathering; validation/example_043 (confronting a cousin's lie) and
  validation/example_046 (public figure confessing) -> confronting a lie;
  test/example_043 (perceived monster) and test/example_047 (vampire who won't
  drink human blood) -> monster becoming human.
- test/example_038 (Appalachian family tragedy) is a group of one.
- Similar prompts in different splits share a group, so the rule holds when a
  run mixes splits: "haunted house" (train) and "someone haunted" (test) ->
  haunted; "myth or legend fulfilled" (validation) and "mythological character
  meets the present" (test) -> mythology; "mysterious object" (train) and
  "mysterious letter" (test) -> mysterious object.

Test split group sizes: dropping a facade 11, mythology 10, dedicated life to a
goal 10, haunted 8, monster becoming human 8, mysterious object 7, Appalachian
tragedy 1. A valid assignment exists only if no group holds more than half the
stories in a run, so **a small test run must draw its stories from several
groups** (e.g. the first 5 test stories are all "mythology" and would fail).

Other datasets need their own group file, or none; decide case by case.
