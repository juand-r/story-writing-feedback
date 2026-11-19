# Observations register

Findings about model behaviour that matter for the analysis, with the evidence and what would
settle open questions. Append new entries with a date; do not rewrite old ones.

## 2026-11-18 — Some authors return the draft unchanged (canary v3)

**What happens.** Asked to revise, Qwen3.8-27B and Gemma-4-31B often hand back their draft
unchanged or nearly unchanged when the editor's letter is about a *different* story (the
mismatched control, R2x–R5x). Qwen does the same when there is no letter at all (self-revision,
R1). With the letter about their own story (R2–R5) every author makes real changes.

**Evidence** (canary v3, 5 test stories; Qwen and Llama at their adopted settings, Gemma at
1.2 / 0.95, GPT-5.5 and Opus 5.5 at API defaults). "Similarity" is the word-level similarity
between revision and draft (`swf.checks.similarity`, difflib ratio over words; 1.0 = same words in
the same order). Numbers recomputed from `outputs/canary-v3/*.jsonl`:

| Author | R1 (no letter): >= 0.95 / median | R2–R5 (letter about this story): >= 0.95 / median | R2x–R5x (letter about another story): >= 0.95 / median |
|---|---|---|---|
| Qwen3.8-27B | 5/5 / 0.99 | 0/20 / 0.84 | **20/20** / 1.00 |
| Gemma-4-31B | 1/5 / 0.93 | 0/20 / 0.69 | **17/20** / 0.98 |
| Opus 5.5 | 0/5 / 0.59 | 0/20 / 0.62 | 2/20 / 0.84 |
| Llama-3.1-8B | 0/5 / 0.70 | 0/20 / 0.61 | 0/20 / 0.77 |
| GPT-5.5 | 0/5 / 0.44 | 0/20 / 0.62 | 0/20 / 0.60 |

Exact copies of the draft:
- **Qwen:** 13 of 20 mismatched revisions and 1 of 5 self-revisions. "Exact" here means identical text, which is also identical words and similarity 0.999 or more.
- **Gemma:** the count depends on the definition. 3 of 20 mismatched revisions are identical text; 5 are the same words when spacing is ignored; 7 have similarity 0.999 or more. None of its self-revisions is a copy.

Examples:
- **Qwen, story 020:** the self-revision and the mismatched revision R2x are both character-for-character copies of the draft.
- **Qwen, story 004, R4x:** five small edits, such as "precision of a conservatory student," becoming "precision,".
- **Gemma, story 020, R2x:** seven small edits, such as "looking for" becoming "chasing".
- **Gemma, story 010, R4x:** the exception, a real rewrite (1,306 words became 1,557).

**Why it is allowed.** The letter-revision prompt (P4) says "act on the suggestions you find
persuasive, and set aside any you do not". A letter quoting passages that are not in the story can
reasonably be set aside entirely. The self-revision prompt (P3) asks the author to "revise Part Two
in whatever ways you judge will improve it", which permits very small changes. The red-team brief
anticipated this (item 14).

**Change with settings (Qwen).** At 1.2 / 0.95 (canary v2), Qwen's self-revisions did change the
draft (similarity 0.68–0.98). At its recommended settings (0.7 / 0.8 / top-k 20 / presence
penalty 1.5) they do not. The presence penalty does not discourage copying, because vLLM applies
it only to tokens already in the answer, not to tokens in the prompt (vLLM 0.19.1,
`vllm/model_executor/layers/utils.py`, `apply_penalties`: `logits -= presence_penalties * output_mask`;
the prompt only enters the repetition penalty, which is 1.0 here, i.e. off).

**Consequences for the analysis.**
1. **Measuring the mismatched control.** For Qwen and Gemma, a mismatched letter mostly produces
   "no revision". That fits the question "does the letter's content matter?": these authors notice
   the letter does not fit their story. But a flattening score computed on an unchanged draft
   measures the draft, not a revision. Report the share of near-copies per author and condition next
   to every flattening comparison. Consider comparing conditions only on revisions that changed.
2. **Self-revision as the baseline.** For Qwen at its adopted settings, R1 is effectively "no
   revision". Comparing matched letters with R1 then measures "letter vs. nothing" for Qwen, but
   "letter vs. a real self-revision" for the other authors. Keep this asymmetry in mind when pooling.
3. **Do not change the prompts mid-experiment to force changes.** P3 and P4 are verbatim from the
   design (`initial-brainstorm.txt`). Any change would be a design decision for JD.

**Open (what would settle it).** Five stories is a small sample. The full run (or a larger canary)
will show the rates per author with confidence intervals. One more question: is Qwen's copying a
result of its settings? That could be tested by re-running Qwen's R1 and R2x–R5x prompts at 1.2
on the same stories. It is not run; that is JD's call.

**Follow-up 2026-11-18:** JD changed both revision prompts to ask for real revisions (letter
revisions may instead decline briefly, with a reason): `docs/run-settings.md`, "Decision 2026-11-18 —
revision prompts". Canary v4 measures the copy rates again under the new prompts.

**Result 2026-11-18 — canary v4 (new revision prompts; `scripts/compare_copy_rates.py`).** The
"make real revisions" sentences did not change Qwen's or Gemma's behaviour. Revisions at
similarity >= 0.95 to the draft (exact copies in brackets):

| Author | R1 v3 → v4 | R2x–R5x (letter about another story) v3 → v4 |
|---|---|---|
| Qwen3.8-27B | 5/5 (1) → 5/5 (1) | 20/20 (13) → 20/20 (12) |
| Gemma-4-31B | 1/5 (0) → 2/5 (0) | 17/20 (3) → 17/20 (6) |
| Opus 5.5 | 0/5 → 0/5 | 2/20 → 0/20 |
| Llama-3.1-8B | 0/5 → 0/5 | 0/20 → 0/20 |
| GPT-5.5 | 0/5 → 0/5 | 0/20 → 0/20 |

No author used the new option to decline briefly (0 declined revisions in all five stores). The
prompt reached Qwen as intended (stored request of `test/example_020|Qwen/Qwen3.8-27B|R1` contains
the sentence; settings as configured) and Qwen still returned the draft character for character.
In P3/P4 the instructions come first and ~1,600 words of story, draft and note (or letter) follow;
whether moving the instruction after the draft would change this is untested. Matched-letter
revisions are unaffected for every author. Llama's remark openings: 24 of 45 revisions (v3: 19).

## 2026-11-18 — Llama's revisions keep large blocks of the draft (JD, story 040)

JD noticed that Llama's revisions of story 040 look alike: all nine (canary v4) open with the
draft's first sentence ("Medusa's gaze lingered on the cityscape as she pondered the words of her
sisters…"), and four keep the first 183–524 words of the 643-word draft word for word, then change
or extend the ending (R4x keeps 524 words and adds about 470). 35–80% of each revision's sentences
are copied verbatim from the draft. Word similarity to the draft (0.51–0.88) understates this,
because long unchanged stretches sit next to rewritten ones.

Across all 5 stories (canary v4, 45 revisions each), median share of a revision's sentences copied
verbatim from the draft: Qwen 0.92, Gemma 0.73, Llama 0.59, Opus 0.23, GPT-5.5 0.20. Revisions that
keep at least the first 30% of the draft word for word: Qwen 19, Gemma 16, Llama 7, GPT-5.5 3, Opus 0.
(Computed with sentences of 4+ words split at . ! ? and closing quotes; a remark line at the start is
skipped.) Implication: report how much of each revision is new text, not only whether it is a copy.

**Result 2026-11-18 — reminder test** (the request repeated at the end of every revision prompt;
Qwen and Gemma, 5 stories, revisions only; jobs 128118, 128119; datasets
`latkes/story-writing-feedback-diag-reminder-{qwen3.8-27b,gemma-4-31b}`). A small effect; copying
mostly stays. Near-copies (similarity >= 0.95; exact copies in brackets), and the median share of a
revision's sentences copied word for word from the draft:

| Author | Condition | canary v4 | with the reminder |
|---|---|---|---|
| Qwen | R1 (no letter) | 5/5 (1), 0.97 | 5/5 (0), 0.97 |
| Qwen | letter about another story | 20/20 (12), 1.00 | 17/20 (6), 0.97 |
| Gemma | R1 (no letter) | 2/5 (0), 0.71 | 0/5 (0), 0.62 |
| Gemma | letter about another story | 17/20 (6), 0.93 | 13/20 (6), 0.88 |

Matched-letter revisions are unchanged for both. For the first time an author used the decline
option: Qwen, story 020 R3x (letter about story 040): "I cannot revise the provided draft to match
the editor's letter, as the two documents describe entirely different stories. ..." (239 words);
this led to a better declined test (`swf.parse.is_declined_revision`: under half the draft's
length, or opening with a refusal). No remark openings or closings, loops or word salad.

## 2026-11-18 — Remark removal in the full run, read by hand (Qwen and Opus)

Written 2026-11-18 22:26 CST. Source: `outputs/full-validation/clean/<model>_review.md` from
`scripts/strip_remarks.py`, which lists every removal in full. I read every removal for the two
authors that had finished (Qwen3.8-27B and Opus 5.5; 520 drafts and revisions each).

| Author | Texts with something removed | Declined revisions (note instead of story) | Wrong before the fixes below |
|---|---|---|---|
| Qwen3.8-27B | 7 | 1 | 1 (removal stopped too early) |
| Opus 5.5 | 36 | 0 | 2 (a separator line left at the end) |

- **Every removal is a revision with a letter about another story (R2x–R5x).** The author first
  explains that the letter does not match its story, then gives the revision. Opus does this as a
  short italic note before (34) or after (2) the story. This follows from the reminder at the end of
  the revision prompt, which allows the author to say why it makes no revisions. In the 5-story test run
  (canary v4, no end reminder) Opus had 1 removal.
- **No story text was removed** in any of the 43 cases. I checked where each cleaned text starts and
  ends.
- **The declined Qwen revision** (example_016 R4x) is a 159-word note: "I must decline the request to
  revise Part Two as instructed", because the letter describes other characters. It is correctly kept
  out of the measures.

**Errors found and fixed (each with a failing test first, in `tests/test_clean.py`):**

1. Qwen example_041 R4x: Qwen planned aloud for 14 paragraphs ("Let's look at the editor's letter
   again", "Hypothesis", "Decision", "Draft Expansion Strategy", "Let's write the revised version.")
   before a `***` line and the story. Removal stopped after 5 paragraphs, because the sixth names the
   letter without "I" or "my". New rule: once a remark was removed, if every paragraph up to a separator
   line talks about the task, remove up to and including the separator.
2. Opus example_028 R2x and 030 R4x: the story ends with `---` and then an author's note. The note was
   removed but the `---` stayed. New rule: a separator line just before a closing block goes with it.

After both fixes, the earlier validated output (canary v4 and the reminder test, 51 removals) is byte
for byte unchanged, and `scripts/check_clean_on_human.py` finds 0 of 460 human-written texts changed.
Gemma and Llama are still running; their removals will be read the same way.

### Follow-up: Llama-3.1-8B (written 2026-11-18 22:59 CST)

I read all Llama removals (`outputs/full-validation/clean/llama-3.1-8b_review.md`; 516 drafts and
revisions, 4 more were cut off by the length limit and are not cleaned, see below).

- **196 texts have something removed** (all revision types, R1 to R5x). Most are a label alone:
  "Revised Part Two:" (127 times), "Part Two:" and similar. The others are an opening sentence ("I
  agree with the editor's suggestions and will revise Part Two accordingly. Here's the revised
  version:") and/or a closing list of the changes made ("I made the following revisions:" plus bullets).
- **One removal was wrong** (story text lost): example_000 R4. A story paragraph slipped in "In Part One,
  she had aggressively requested docking ..." and was removed because it names Part One. Fixed: naming
  Part One/Two now counts only with first person, talk about the task, or a short label.
- **Nine closing remarks were missed** (remark text stayed in the story): 004 R5x, 006 R2x, 008 R3x,
  014 R3x, 021 R2x, 033 R1, 042 R3x, 045 R4x and 047 R3x had wordings the rules did not cover ("I believe
  these revisions", "The revised version maintains", "I also made", "In the revised version, I have", "I
  decided/chose to revise the draft", "I made significant changes to the draft"), and 033 R1 had a
  five-paragraph closing block, longer than the four paragraphs the rule looked at. Fixed with tests.
  (042 R3x was caught by the "I also made" fix. I had not seen it while reading: my reading list showed
  only the opening of the 106 texts whose only removal was a label. Their endings, and those of texts
  with no removal, are covered by the scan in the next point.)
- After the fixes, a scan of every cleaned text from Qwen, Opus and Llama finds no first or last
  paragraph that speaks in the first person about revising, the editor, the draft or Part One/Two.
  Earlier validated output and the Qwen and Opus full-run output are unchanged; 0 of 460 human texts
  change.

## 2026-11-18 — Four Llama revisions never stop (full run)

Llama job 128167 ended FAILED because 4 of its 468 revisions hit the length limit (the pipeline treats a
cut-off output as a failure): example_006 R3x, 012 R5x, 030 R5x and 046 R5x, all with a letter about
another story. The limit was the model's full context (about 30,000 output tokens; `max_tokens` is
unset, so the server allows everything that fits in 32,768). Each output is about 24,000 words: the
story keeps going and repeats itself ("feeling a sense of hope and possibility") until the limit. I did
not regenerate them: JD approved rewriting only for word-salad letters, so these 4 stay marked as
failed (`truncated`) and are left out of the measures. Whether to regenerate them is JD's decision.

## 2026-11-18 — Copy rates in the full run (Qwen, Opus, Llama)

From `scripts/compare_copy_rates.py outputs/canary-v4 outputs/full-validation`. "Near" = word
similarity to the draft of at least 0.95 (1.0 = the same words).

| Author | R1 (no letter) | Letter about this story | Letter about another story |
|---|---|---|---|
| Qwen3.8-27B | 45/52 near (19 exact) | 25/208 near (5 exact) | 177/208 near (107 exact), 1 declined |
| Opus 5.5 | 0/52 | 0/208 | 1/208 near (0 exact) |
| Llama-3.1-8B | 0/52 | 0/208 | 2/204 near (0 exact) |

The 5-story test run showed the same pattern: Qwen mostly returns its draft unchanged unless the letter
is about its own story; Opus and Llama always rewrite.

### Follow-up: Gemma-4-31B (written 2026-11-18 23:15 CST)

Gemma finished (job 128166, 780/780). I read all removals in
`outputs/full-validation/clean/gemma-4-31b_review.md`: **7 texts**, all revisions with a letter about
another story (R2x 3, R4x 2, R3x 1, R5x 1). Each removal is a note that the letter belongs to another
story ("*Note: The Editor's Letter provided appears to be for a completely different story ...*"),
sometimes followed by a `***` line. **All 7 are correct**; no story text was removed. One revision is
declined (example_013 R5x: "My draft needs no revisions because the editor's letter is for an entirely
different story."), correctly kept out of the measures. The scan of first and last paragraphs finds
no remaining remark.

Copy rates (same definitions as the table above): R1 3/52 near (0 exact); letter about this story
0/208; letter about another story 156/208 near (29 exact), 1 declined. Like Qwen, Gemma mostly returns
the draft almost unchanged when the letter is about another story, but it rarely does so with no letter.

### Follow-up: the 4 Llama retries (written 2026-11-19 00:56 CST)

JD approved regenerating them with a new seed ("yes on both"). Job 128295 sent only those 4 again
(`...|attempt=2`, new seed). All 4 stopped normally on the first retry (006 R3x 556 words, 012 R5x
987, 030 R5x 896, 046 R5x 1,282; drafts 449, 708, 779 and 587 words). I read them: ordinary stories, no
word salad, no repetition loop; 046 R5x is more than twice the draft's length (a soft flag only). Remark
removal for the two that had remarks (006 R3x: an opening note and label and a closing note; 046 R5x:
a label) is correct, so Llama now has 198 cleaned texts. The checker passes (0 hard failures) and the
final dataset has 784 rows: the 4 cut-off tries are kept with status `truncated` next to their retries.
Llama's copy rates with a letter about another story are now 2/208 near copies (was 2/204 without the
4).

## 2026-11-19 — Condition "+note" (all editors see the author's note)

Written 2026-11-19 02:25 CST, updated as authors finish. Source: `outputs/full-validation-note/`.

**Qwen3.8-27B** (job 128318, 780 rows, final on HF, read back). Every +note letter prompt contains the
author's exact note exactly once (checked on all 156 +note letters); 0/208 letters fail to parse, 0 word salad. Checker hard
failures 3, all copying, not pipeline faults: in 025 and 026 R1 equals letter revisions word for word
(all copies of the draft), and in 023 six revisions are identical to each other and differ from the
draft by one character (similarity 0.999). Remark removal read by hand: 7 texts, all letter-about-
another-story revisions where Qwen first explains the mismatch (and in 013 R2x+note plans aloud) before a
`***` line; all correct. 2 declined (001 R2x+note, 041 R2x+note: "I cannot revise Part Two ..."), both
real declines. Copy rates (columns include the shared R5/R5x, so they move only through R2–R4): letter
about this story 19/208 near copies (no note: 25/208), letter about another story 184/208 (no note:
177/208). Letters naming the author's aims or note (word search in `scripts/note_letter_stats.py`):
47 of 156 +note letters, against 36 of 156 in the no-note run, which never saw a note (the search also
matches words like "intent"). An earlier ad-hoc search gave 53; it matched more loosely ("aimed"),
so it is replaced by the committed script's number.

**Remark removal in the +note run, read by hand (written 2026-11-19 03:21 CST).** The 208 shared texts per author
(R1, R5, R5x and the draft) are cleaned exactly as in the full run, where they were already read. New
+note texts with something removed: Qwen 7, Opus 37, Llama 136 (plus 2 declined: 028 R2x+note "I won't be
writing a revised Part Two ...", 028 R4x+note "I cannot fulfill your request ..."), Gemma 7 (plus 1
declined). All were read, along with every cleaned text's first and last paragraph. Errors found, each
fixed with a test first, and none changing any other text in any run (0 of 460 human texts change):

- Opus 024 R3x+note and 026 R3x+note: the opening note was removed but the bullet list of changes after
  it stayed at the start of the story.
- Llama 000 R2x+note, 025 R3x+note, 033 R3x+note, 034 R3x+note: closing remarks with new wordings ("I did
  not revise ...", "I hope this revised version ...", "I made (several) revisions to ...").
- Llama 006 R2x+note: after an opening remark, a paragraph about the editor's letter without "I" stopped
  the removal; two remarks and a label stayed.
- Llama 010 R4x+note: a three-paragraph closing block ("I've also slowed ...", "Finally, I've ended
  ...") was not recognised, so all of it stayed.
- Gemma 045 R4x+note: first-person planning ("looking at my own draft ...") followed by "Here is the
  revised Part Two:" stayed at the start.

The scores of Opus, Llama and Gemma +note are recomputed with the fixed cleaner before the final upload.

## 2026-11-19 — Data validation of all 8 final datasets

Written 2026-11-19 04:14 CST. A separate data-validator agent read all 8 datasets (both runs, four authors) against the
red-team brief. Verdict: anomalies, none that makes the no-note vs +note comparison invalid. Confirmed
by it and consistent with my own checks: row counts and statuses; every truncated row has an ok retry with
the same prompt and a new seed; no word salad; the copied stages in each +note dataset are identical to the
full run; every +note letter prompt holds the note once and is otherwise identical to the no-note prompt;
every revision prompt holds the right letter; settings match the configs in every row; HF data equals the
local stores. Its findings, each checked by me:

1. **Three Llama texts still held remarks** (full run 032 R2x: closing advice to the writer; +note 010
   R2x+note and 028 R3x+note: the story written twice, the second after "Revised Part Two:" or "Here's
   the revised version:"). Confirmed by reading them; fixed in swf/clean.py with tests (only the text
   after the last such marker is kept); only these 3 texts change in any run. Llama is re-scored and
   re-uploaded in both runs.
2. **Llama sometimes repeats its own paragraphs** (e.g. 003 R5, 1,905 words, in both runs since R5 is
   shared). The checker's rule (near-repeats of 30+ word paragraphs at similarity 0.8) finds 2 in 003 R5;
   the validator counted 19 by a looser definition. It found the same number of such texts in the
   stages that differ (6 without the note, 6 with it). These texts are scored; Llama's absolute scores
   carry this caveat.
3. **Declined revisions differ slightly by condition** (Llama +note 2, no note 0; Qwen +note 2, no note 1),
   so some +note stages have 51 scored stories. Comparisons should pair stories that have a text in both.
4. **+note letters and revisions are new random samples** (the seed follows the request id), so part of
   any per-story difference between conditions is sampling noise, not the note.
5. **A Chinese word in an editor's answer** (no-note Gemma story 045, E_hermeneutic: "It reads as a爽文
   (cathartic victory story)"). The validator said it reached the author; it did not: it is in the
   editor's private notes, not in the LETTER (checked: no CJK characters in any letter of either run).
