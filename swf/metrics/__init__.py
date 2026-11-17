"""Narrative-flattening measures re-implemented from Li et al., arXiv:2605.27878v2.

Modules:
    thematic: thematic motion (CV of adjacent-sentence embedding jumps), shuffle null.
    affect: GoEmotions top-1 labels grouped into affect families; affective charge.
    style: StyleDistance embeddings, unbiased MMD^2, across-story variance.
    length: length residualization (Appendix G).

Every metric takes the sentences of one continuation (or a set of continuations);
sentence splitting happens elsewhere. Model-dependent parts (embedders, classifiers)
are passed in as functions so tests can use fakes.
"""
