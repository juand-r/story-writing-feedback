# Analysis plan: flattening scores, full run and +note run (2026-12-02)

Written before any test was run, so the tests cannot be chosen after seeing results. JD asked:
(1) what questions should we ask, and (2) are any score differences meaningful, and are they
statistically significant (two separate questions).

## Data

`outputs/<run>/measures/<author>/per_text.csv` for runs full-validation and full-validation-note,
authors Qwen3.8-27B, Gemma-4-31B, Llama-3.1-8B and Opus 5.5 (GPT-5.5 not run). 52 validation stories.
Declined revisions are not scored (checked 2026-11-19), so a few conditions have 50 or 51 stories;
every comparison uses only the stories that have a score in both conditions being compared.

## Questions

From the design (docs/framework.md section 1) plus the +note condition:

- **Q0. Does revising change the scores at all?** R1 (self-revision, no letter) vs the draft P0.
- **Q1. Does an editor's letter help more than revising alone?** Each matched-letter revision R2–R5
  vs R1.
- **Q2. Does the content of the letter matter?** Each matched revision Rk vs its mismatched control
  Rkx (a letter of the same kind written about another story). This is the central control.
- **Q3. Does the kind of reading matter?** R2 (craft), R3 (creativity), R4 (meaning) and R5
  (author's aims) compared with each other.
- **Q4. Does it matter whether the editors see the author's note?** Rk+note vs Rk and Rkx+note vs Rkx,
  k = 2, 3, 4 (R1, R5 and R5x are identical in both runs).

Also reported for every revision: the change from the draft, and how far it moves toward the human
endings.

## Measures

Primary, one number per text: **thematic motion** (`thematic_cv`) and **affective charge**
(`affective_charge`). Length (`n_sentences`, `n_words`) is reported with every comparison, because
revisions change length. The two style measures (style distance from human, style variety vs human)
are one number per condition; testing them needs the sentence style vectors, which measure_run.py
does not save; they are handled in a second step (below).

## Statistical significance

- Unit: a story, within one author; comparisons are paired (the same story in both conditions).
- Per author: mean paired difference with a 95% bootstrap confidence interval (10,000 resamples of
  stories, seed 20261202) and a two-sided Wilcoxon signed-rank test.
- All four authors together: the same, over all (author, story) pairs, with the bootstrap resampling
  stories within each author.
- Q3: Friedman test across R2–R5 per author (one test per author and measure).
- Multiple comparisons: Holm correction within each question (Q0–Q4), over all its comparisons,
  authors and both primary measures. Both raw and Holm-adjusted p-values are reported; "significant"
  means Holm-adjusted p < 0.05.

## Meaningful size (a separate question)

A difference can be significant and still too small to matter. Two yardsticks, reported for every
comparison:

1. **Share of the draft-to-human gap**: (mean of condition B - mean of condition A) divided by (human
   mean - draft mean), for the same author and stories. 100% would close the whole gap between the
   draft and the human endings; negative moves away from human. Not reported where the gap is smaller
   than one standard error of the human mean, because the ratio is then meaningless (e.g. Llama's
   affective charge already matches the human value).
2. **Standardized paired effect** d_z = mean difference / SD of the differences.

Proposed threshold, for JD to accept or change: a difference is *meaningful* if it moves the score by
at least 25% of the draft-to-human gap. This is a judgement about the research question, not a
statistical rule.

## Sensitivity analyses (labelled as such, not the main result)

- **Length:** the length correction is not decided (docs/metrics-decisions.md item 8). As a check
  only, the per-text scores are residualized on log(number of sentences), fitted on all texts of one
  author and run together, and the tests are repeated.
- **Copying:** Qwen and Gemma often return the draft almost unchanged (word similarity >= 0.95).
  The main analysis keeps every revision; a sensitivity analysis drops the pairs where either text is
  such a near copy.

## Style measures (second step)

A committed script embeds every text's sentences with StyleDistance (as measure_run.py does) and
saves the vectors; then a paired permutation test (swapping the two conditions within each story,
5,000 permutations, seed 20261202) gives p-values for the differences in style distance and style
variety between two conditions. Same questions, same Holm correction.

## Outputs

`scripts/analyze_scores.py` writes tables to `outputs/analysis/2026-12-02/`; the write-up goes in
`docs/analysis-2026-12-02.md`, written from those tables.

## Amendment (2026-12-02, before the style tests were run; the per-text tests had been run)

For the style permutation tests, the MMD kernel width is fixed once per comparison (median heuristic on
the human sentences plus both conditions' sentences) instead of being re-estimated in each permutation,
which would take about a day of computing. Both conditions in a comparison are then measured with the
same kernel. The observed style differences therefore differ slightly from the per_condition.csv values,
which re-estimate the width per condition. Everything else is as planned (5,000 permutations, seed
20261202, Holm within each question).

## Amendment 2 (2026-12-02, before the style tests were run)

Style distance (MMD²) in the permutation tests uses all sentences of the texts instead of a random 1,000 per
group. Because a permutation only moves whole texts between the two conditions, the kernel sums between
every pair of texts are computed once and each permutation is a weighted sum of them, which is exact and
takes seconds instead of about ten hours. Checked against swf.metrics.style.mmd2_unbiased on test data
(tests/test_analyze_style.py). The kernel width stays fixed per comparison (amendment 1).
