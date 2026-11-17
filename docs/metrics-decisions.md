# Flattening measures: choices the paper leaves open

Li et al. (arXiv:2605.27878v2) released no code, so `swf/metrics/` rebuilds the
three measures from the paper's appendices. Where the paper does not say how
to compute something, we chose the most literal reading and kept the
alternatives as options in the code. This file records each choice so it can
be revisited. Append new entries with a date; do not rewrite old ones.

Recorded 2026-11-17, when the code was written (commit "Add flattening
measures from Li et al.").

## Substitutions (these change absolute numbers)

| What | Paper | Ours | Effect |
|---|---|---|---|
| Affect classifier | `SamLowe/roberta-base-go_emotions` fine-tuned on 12,000 literary sentences (Appendix C); the fine-tuned model is not released | The same starting model without the literary fine-tuning, revision `d75048347613a25d77de8cf6412eaae9fa7b26be` | Affect shares will not match the paper's numbers. Comparisons between our own conditions are still valid, because every condition uses the same classifier. |

Not substitutions: the style model is the exact snapshot the paper names
(`StyleDistance/styledistance`, revision
`b7df5f0b0480773c097ba3121d83ca32b71015ca`). The thematic embeddings use
the paper's model, OpenAI `text-embedding-3-large` at 3,072 dimensions; OpenAI
offers no dated version of it to pin.

## Choices where the paper is silent

| # | Measure | Question the paper leaves open | Our default | Alternative (option in code) | How much it matters |
|---|---|---|---|---|---|
| 1 | Thematic motion | Is the standard deviation in the coefficient of variation divided by n−1 (sample) or n (population)? | n−1 (`ddof=1`) | `ddof=0` in `thematic.coefficient_of_variation` / `thematic_motion` | About 5% for a text with 11 sentence-to-sentence steps; less for longer texts. Same for every condition. |
| 2 | Thematic motion | The shuffle baseline reorders a story's sentences 200 times; how are the 200 results summarized? | Mean | `null_statistic="median"` in `thematic.shuffle_null` | Unknown until we run it. |
| 3 | Thematic motion | Random seed for the 200 reorderings | Must be given by the caller (the paper reports none) | — | Results are reproducible only with the seed recorded. |
| 4 | Style (MMD) | The kernel width is the median of pairwise distances; are a vector's zero distances to itself counted? | Not counted (distinct pairs only) | `include_self_pairs=True` in `style.median_heuristic_bandwidth` | Small; counting zeros lowers the width. |
| 5 | Style (MMD) | How the paper draws its "up to 1,000 sentence vectors per group" | Uniform, without replacement, with a seed | `seed` argument of `style.style_mmd2` | Small, but must be seeded to reproduce. |
| 6 | Style (variance) | Covariance divided by n−1 or n | n−1 (`ddof=1`) | `ddof=0` in `style.across_story_variance` | Cancels in the ratio to human when both sets have the same number of stories. |
| 7 | Style | Numeric precision: the StyleDistance weights are stored in bfloat16 and recent `transformers` versions run them that way by default | Compute in float32 | `dtype="bfloat16"` in `style.make_styledistance_embedder` | We measured it: bfloat16 changed across-story variance by about 2% (0.102 vs 0.104 on a 5-sentence test). |
| 8 | Length correction (Appendix G) | "Realized sentence length" — measured how? Fit on all conditions together or one at a time? Applied to which measures? | Number of sentences (as in Appendix H.1); the function fits only on the values it is given, so the caller decides the grouping | `length.residualize_by_length` | Matters when conditions differ in length; to decide before analysis. |
| 9 | Affect, style | Sentences longer than the model's input limit (512 tokens) | Stop with an error; never cut the sentence | — | Guarantees no silent truncation. |

## Not built yet

- The fixed-sample check for style variance (Appendix H.2, "K = 8"
  sentences per continuation). Read literally, the expected centroid of a
  random sample equals the full centroid, so the check would change nothing;
  the paper also does not say how texts with fewer than 8 sentences were
  handled.
- The mean pairwise distance of Appendix I.3, the style PCA, the surface-text
  checks (Appendix F.3), bootstrap confidence intervals and mixed-effects
  models (Appendix H). These are analysis steps, to be built with the analysis.
- The OpenAI embedding wrapper has been tested only with a fake client.
