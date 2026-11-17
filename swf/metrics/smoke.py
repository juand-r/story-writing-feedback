"""One-off smoke test: load the real affect and style models on CPU and score 5 sentences.

Run with: .venv/bin/python -m swf.metrics.smoke

Downloads about 750 MB on first use (GoEmotions RoBERTa ~500 MB, StyleDistance ~250 MB).
Not part of pytest. Thematic embeddings are not exercised (they need the paid OpenAI API).
"""

import numpy as np

from swf.metrics.affect import (
    SUBSTITUTE_CLASSIFIER_ID,
    SUBSTITUTE_CLASSIFIER_REVISION,
    affect_profile,
    make_hf_goemotions_scorer,
)
from swf.metrics.style import (
    STYLE_MODEL_ID,
    STYLE_MODEL_REVISION,
    across_story_variance,
    make_styledistance_embedder,
    mmd2_unbiased,
)
from swf.metrics.thematic import thematic_cv_from_embeddings

SENTENCES = [
    "The kettle screamed, and Margaret did not move to take it off the stove.",
    "Why had he left the letter on the table, folded twice, as if it were nothing?",
    "She was furious with him, with herself, with the whole stupid house.",
    "Outside, the rain kept on, steady and grey.",
    "Wow, I never expected the old man to be her father!",
]


def main() -> None:
    """Score SENTENCES with both models and print the results."""
    print(f"affect model: {SUBSTITUTE_CLASSIFIER_ID}@{SUBSTITUTE_CLASSIFIER_REVISION} (SUBSTITUTION)")
    scorer = make_hf_goemotions_scorer()
    scores = scorer(SENTENCES)
    profile = affect_profile(SENTENCES, lambda _: scores)
    for sentence, label, row in zip(SENTENCES, profile.top1, scores, strict=True):
        print(f"  top1={label:<12} p={row.max():.3f}  {sentence}")
    print("  main-family prevalence:", {k: round(v, 3) for k, v in profile.prevalence.items()})
    print("  charge:", {k: round(v, 3) for k, v in profile.charge.items()})
    soft = affect_profile(SENTENCES, lambda _: scores, method="soft")
    print("  soft prevalence:", {k: round(v, 3) for k, v in soft.prevalence.items()})

    print(f"style model: {STYLE_MODEL_ID}@{STYLE_MODEL_REVISION}")
    embed = make_styledistance_embedder()
    emb = embed(SENTENCES)
    print(f"  embeddings shape={emb.shape}, row norms={np.round(np.linalg.norm(emb, axis=1), 4).tolist()}")
    cos = emb @ emb.T
    print("  pairwise cosine similarity:\n", np.round(cos, 3))
    print("  MMD^2 (first 3 vs last 2, median bandwidth):", mmd2_unbiased(emb[:3], emb[3:]))
    print("  across-story variance of 5 one-sentence 'continuations':", across_story_variance([e[None] for e in emb]))
    print("  thematic CV computed on style vectors (wiring check only):", thematic_cv_from_embeddings(emb).cv)


if __name__ == "__main__":
    main()
