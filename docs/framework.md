# Story-writing feedback: experimental framework

Version 1, 2026-11-17. Design source: `initial-brainstorm.txt` (prompts P0–P4).
Build plan for the code: `docs/plan.md`. Items marked **OPEN** need a decision
from JD before the first test run.

## 1. Question

Can an LLM give a reading of a story that leads to meaningful revisions, where
"meaningful" is measured as a decrease in narrative flattening (Li et al., 2026)?

Sub-questions:

1. Does revising after an editor's letter reduce flattening more than revising
   with no editor (self-revision)?
2. Does the kind of reading matter? We compare four editors: craft (quality),
   creativity (novelty), hermeneutic (meaning), and one that responds to the
   author's own stated aims.
3. Does the *content* of the reading matter, or does any well-formed letter
   with specific revision requests help? This is what the mismatched-letter
   control tests (section 4.3).
4. JD's open point from the brainstorm: if revisions improve, is it the
   interpretation itself, or the clear editing instructions, or the author's
   ability to act on them? Conditions 3 and 4.3 separate part of this; author
   ability is varied by using several models of different strength.

## 2. Data

**Tell Me A Story** (Huot et al., 2024, arXiv:2410.02603; CC-BY 4.0): 230
human-written stories, each written to a detailed writing prompt (123 train,
52 validation, 55 test). Downloaded and checked by `scripts/download_tmas.py`;
file hashes pinned in `docs/data.lock`.

Story length in words (all 230): minimum 547, 25th percentile 1,031, median
1,399, 75th percentile 1,893, maximum 2,812.

**Split into Part One and Part Two (decided by JD 2026-11-17).** Part One is
about the first 40% of the story's words; Part Two is the rest and is the
matched human continuation. The model writes its own Part Two to the same
length as the human one. The cut never falls inside a sentence:

1. In every TMAS story each paragraph is one line. Cut at the paragraph break
   closest to 40% of the words, if one lies between 35% and 45%. A paragraph
   break counts only if the paragraph before it ends a sentence and the next
   line is not just a punctuation mark (a few stories have lines holding only
   a quotation mark or an ellipsis).
2. Otherwise, cut at the sentence break closest to 40%.

The nearest paragraph break is within 5 percentage points of 40% in 226 of the
230 stories, so almost all cuts fall at paragraph breaks. Each story records
which kind of cut it got and the actual share of words in Part One.

Part sizes at a 40% cut (word-based): for the median story, Part One is about
560 words and Part Two about 840; Part Two ranges from about 330 words (shortest
story) to about 1,690 (longest). Li et al. cut at 40% of sentences, so our
draft-stage numbers are close to, but not exactly, their 40% condition.

The TMAS writing prompt (`inputs`) is kept as metadata and is not shown to the
model, because P0 (verbatim from Li et al.) contains only the story so far.

## 3. Models

The model being tested (the author) writes the draft and the author's note and does every
revision. **All editor letters come from one fixed editor model, Qwen3.8-27B** (JD 2026-11-17),
with the open-model settings (temperature 1.2, top-p 0.95, thinking off); **changed 2026-11-18
(JD): Qwen uses Qwen's recommended thinking-off settings (0.7, top-p 0.8, top-k 20, presence
penalty 1.5), because at 1.2 about 10% of its answers turned into word salad** (`docs/run-settings.md`). For Qwen3.8-27B as
author, author and editor are the same model. The first canary (canary-v1) used each author as
its own editor; it is kept as a test of the infrastructure.

| Model | Open/closed | EQ-Bench creative-writing Elo | Runs on |
|---|---|---|---|
| Claude Opus 5.5 | closed | 2,051 | Anthropic API |
| GPT-5.5 | closed | 1,845 | OpenAI API |
| Hemmingway-1 (Altworld; fine-tune of Qwen3.8-27B; 26.9B parameters, 54.7 GB) | open | 1,907 | **On hold** (JD 2026-11-17): not downloaded; added after the other models have run |
| Qwen3.8-27B | open | 1,671 | Spark (downloading, revision `37561816`) |
| Gemma-4-31B-it | open | 1,369 | mll (already downloaded) |
| Llama-3.1-8B-Instruct | open | 711 | Spark (already downloaded) |

Elo is EQ-Bench's head-to-head creative-writing rating (range 200–2,177 across
146 models on 2026-11-17); higher is better. The spread lets us ask whether
feedback helps weak and strong writers differently.

**Judge.** A model that is not one of the writers scores pairwise comparisons
and novelty. **OPEN** — which model (e.g. a Gemini model, if a key is
available). The three flattening measures themselves need no LLM judge.



## 4. Conditions

![Pipeline for one story and one model](figures/pipeline.png)

*Source: `figures/pipeline.svg` (hand-drawn; PNG rendered from it with headless Chromium).*

For each story and each model:

### 4.1 Generate
- **D (draft):** the model continues Part One with P0 (verbatim from Li et al.,
  Appendix B), to `n_words` = word count of the human Part Two.
- **Author's note:** the model writes a note about its draft with P1.

### 4.2 Edit and revise
Four editor letters, each from one call: the P2 wrapper + one lens + the
letter instructions. The editor writes private NOTES and then a LETTER; the
author sees only the LETTER. **A letter that turns into word salad is thrown out and written
again** (JD 2026-11-18): up to 3 tries, each with its own request id and seed; the author only
ever sees the first try that is not word salad (`docs/run-settings.md`, 2026-11-18).

**Revision prompts changed 2026-11-18 (JD; `docs/observations.md`).** Some authors returned the draft
unchanged, so both revision prompts now end with "Make real revisions; do not return the draft
unchanged." The letter-revision prompt (used for the matched and the mismatched letter alike) adds:
"If you *really* think your draft needs no revisions, please say so briefly and why, rather than
writing the draft." Such a short statement is marked "declined" and kept out of the measures.
**Adopted 2026-11-18 (JD):** the same request is also repeated as the last line of every revision
prompt ("Now write your revised Part Two. Make real revisions; ..."), for all authors.

| Revision | Input to the author | Prompt |
|---|---|---|
| R1 | Own draft + own author's note, no editor | P3 (self-revision) |
| R2 | Craft editor's letter (P2.1 + P2.5) | P4 |
| R3 | Creativity editor's letter (P2.2 + P2.5) | P4 |
| R4 | Hermeneutic editor's letter (P2.3 + P2.5) | P4 |
| R5 | Author's-note editor's letter (P2.4 + its own letter variant) | P4 |

Only the author's-aims editor sees the author's note (as in the brainstorm).
An option gives it to the other three editors as well (flag
`--editors-see-author-note`, off by default; see `docs/data-decisions.md`).

Revisions must stay within ±10% of the draft's word count (the prompts say so);
the code records any that do not.

### 4.3 Control: mismatched letter (approved by JD 2026-11-17)

| Revision | Input to the author | Prompt |
|---|---|---|
| R2x–R5x | A letter of the same editor type, written by the same model, about a *different* story | P4 |

Donors are chosen by sampling without replacement, excluding the story itself
and every story written to the same TMAS writing prompt (JD 2026-11-17; groups
labelled by hand, see `docs/data-decisions.md`). Each story uses the same donor
for all four editor types, and every story is a donor exactly once, so the
mismatched condition uses the same set of letters as the matched one.

How to read it:
- If R4 (matched hermeneutic letter) reduces flattening more than R4x, the
  content of that reading mattered.
- If R4 and R4x improve equally, any well-formed letter helps and the reading
  itself did not.
- If R4x is worse than R1 (self-revision), irrelevant advice actively hurts.

Known weakness: a mismatched letter quotes passages that are not in the story,
so the author model may notice the mismatch and ignore the letter. We record
how often each mismatched revision changes the draft at all (edit distance
from D), so we can tell "ignored the letter" apart from "followed it".

### 4.4 Control: generic letter (approved by JD 2026-11-17; run later)

Not part of the first runs. JD: add it to the plan, run it after the other
experiments.

| Revision | Input to the author | Prompt |
|---|---|---|
| R2g–R5g | A vague letter of the same editor type, identical for every story and every model | P4 |

How the four generic letters are made: after the test run, read the real
letters of each editor type, note the critiques that recur, and write one
letter per type in the same format that repeats those critiques in general
terms and says nothing specific to any story. "What to keep" and each
revision's "Where:" become general ("the passages that are working",
GLOBAL); the author's-aims letter marks all three aims NOT YET. Written by
hand (not by a model, so no story-specific detail leaks in), approved by JD,
and committed before it is used.

How to read it, together with the other conditions:
- matched letter vs. generic letter: does advice specific to this story help
  more than vague advice?
- mismatched letter vs. generic letter: does specific but wrong advice help,
  hurt, or get ignored?
- generic letter vs. R1: does any outside critique help? (The generic letter
  uses the same revision prompt, P4, as the real letters; R1 uses P3.)

This adds 4 revisions per story per model when it runs.

### 4.5 Calls per story per model

2 (draft, note) + 4 (editors) + 1 (R1) + 4 (R2–R5) + 4 (R2x–R5x) = **15 calls**.
The generic-letter control, when it runs, adds 4 more (19 in total).
The mismatched revisions reuse existing letters, so the control adds no editor
calls.

## 5. Measurement

Every text scored: human Part Two, D, R1–R5, R2x–R5x.

**Flattening (Li et al., 2026)**, computed on Part Two sentences:
- **Thematic motion:** coefficient of variation of the distance between
  consecutive sentence embeddings. Low = the story moves in even, regular
  steps. One number per text.
- **Affect:** share of sentences in each emotion family (GoEmotions classifier;
  the paper's literary-adapted classifier is not released, so we substitute the
  closest public one — absolute numbers will differ from the paper's). One
  number per text and family.
- **Style diversity:** how varied the writing style is *across* a set of texts
  (StyleDistance embeddings: MMD² against the human set, and variance relative
  to the human set). One number per condition and model, not per story.

Choices we made where the paper does not specify a computation, and the
alternatives kept in the code: `docs/metrics-decisions.md`.

**Other scores (later):** pairwise comparisons by the judge model (each
revision vs. D, matched vs. mismatched); novelty score; TTCW questions
(Chakrabarty et al., 2024, arXiv:2309.14556).

**Fidelity checks on editors:** the share of «quoted» passages in each letter
that appear word for word in the story; whether the letter follows the
required headings.

**Comparisons.** Each story is its own control: compare revisions of the same
draft (R2–R5 vs. R1; R2–R5 vs. R2x–R5x; each vs. D), then average over
stories, separately per model. The human Part Two is a reference point, not a
target.

## 6. What every output must satisfy

- Prompts are verbatim from `initial-brainstorm.txt`.
- No truncation: each request uses the model's full output limit; any response
  cut off by the limit is a failure, is not passed to later stages, and is
  reported.
- Every call is saved in full (prompt, response, reasoning text if any, finish
  reason, token counts, model id and revision, sampling parameters) and
  uploaded to HuggingFace as it is produced.
- Before any statistic is computed, raw outputs are read: does the draft
  continue the story? does each letter quote the story? does each revision
  differ from the draft and stay within ±10% length?

## 7. Run plan

1. **Build** the pipeline (in progress; three tracks: data/prompts/pipeline,
   model backends, flattening measures).
2. **Red-team review** of design and code (required before any run).
3. **Test run (canary):** 5 test stories from 5 prompt groups
   (`configs/canary/stories.txt`) through all five models: Llama-3.1-8B and Qwen3.8 on
   Spark, Gemma-4 on mll, GPT-5.5 and Opus 5.5 by API. Scripts: `scripts/canary/`.
   Every output is read before anything is computed from it.
4. **Full run:** all models on a story set to be chosen (TMAS test split, 55
   stories, is the natural first set).
5. **Later:** the generic-letter control (section 4.4), after the other
   experiments.

## 8. Open decisions

1. ~~Part One fraction~~ Decided: 40%, cut at a paragraph or sentence break (section 2).
2. ~~Sampling settings~~ Decided by JD 2026-11-17: open models temperature 1.2,
   top-p 0.95, thinking OFF; GPT-5.5 and Opus 5.5 at API defaults with medium
   effort. Full table and implementation details: `docs/run-settings.md`.
   Changed 2026-11-18 (JD): Qwen3.8-27B uses Qwen's recommended thinking-off settings
   (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5).
   Changed 2026-11-18 (JD): Llama-3.1-8B uses Meta's recommended temperature 0.6, top-p 0.9.
3. ~~Thinking on or off~~ Decided by JD 2026-11-17: thinking OFF for the open
   models (Qwen3.8 and Gemma-4 via `chat_template_kwargs: {enable_thinking: false}`;
   Llama-3.1 has no thinking mode). May be tried on later. Claude Opus 5.5 cannot
   turn thinking off (the API rejects it); GPT-5.5 uses its default (thinking on, medium effort).
4. P1 (author's note) says "the story below" but contains no story; is it a
   second turn in the same conversation as P0?
5. Judge model.
6. Where Hemmingway-1 runs (on hold until the other models have run).

## 9. Known limitations

- The flattening measures are proxies (Li et al. say so); they were built to
  compare model families, not revisions of one draft.
- Our affect classifier is a substitute for the paper's unreleased one.
- Revising toward a reading could increase flattening as well as decrease it;
  the measures report both directions.
- TMAS stories were written to prompts; New Yorker stories may behave
  differently (corpus choice pending Patrick).
