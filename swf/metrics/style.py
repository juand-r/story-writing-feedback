"""Linguistic diversity: StyleDistance embeddings, unbiased MMD^2, across-story variance.

Paper definitions (Li et al., arXiv:2605.27878v2):
    Appendix F.2: "We encode each sentence with StyleDistance/styledistance, using a local
    HuggingFace snapshot b7df5f0b0480773c097ba3121d83ca32b71015ca ... mean pooling ...
    Embeddings are L2-normalized at inference using normalize_embeddings=True."
    "Style MMD is computed on sentence-level 768-dimensional embeddings."
    Kernel: k(x, y) = exp(-d_cos(x, y)^2 / (2 sigma^2)), d_cos = cosine distance.
    "The bandwidth sigma is chosen separately for each comparison using the median
    heuristic over pairwise distances in the combined sampled human/model vectors."
    "The main MMD function subsamples up to 1,000 sentence vectors per group".
    Centroids: "arithmetic mean within each (story_id, source, position, sample_id) group.
    We do not re-normalize centroids after averaging."
    Appendix G: unbiased MMD^2(H, M) = 1/(n(n-1)) sum_{i != i'} k(h_i, h_i')
    + 1/(k(k-1)) sum_{j != j'} k(m_j, m_j') - 2/(nk) sum_{i,j} k(h_i, m_j);
    V_m = tr(Cov({centroids})), V_m^rel = V_m / V_human.

Ambiguities and the defaults chosen here:
    * Median heuristic: sigma = median of the cosine distances over distinct pairs (i < j) of
      the combined sample. Alternative (`include_self_pairs=True`): also count the zero
      self-distances on the diagonal.
    * Cov: sample covariance (ddof=1, numpy's default); pass ddof=0 for population.
    * Subsampling: uniform without replacement, seeded; the paper does not report a seed.
    * Precision: the StyleDistance snapshot stores bfloat16 weights, and recent transformers
      versions run them in bfloat16 by default (embedding norms then deviate from 1 by ~0.5%).
      The paper does not say. Default here: compute in float32 (`dtype="float32"`, lossless
      upcast of the weights); pass `dtype="bfloat16"` for the stored precision.

The variance measure is defined over a SET of continuations (all stories, cut points and
samples from one source), never over one story.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from swf.metrics._checks import EmbedFn, check_matrix, check_sentences, l2_normalize_rows

STYLE_MODEL_ID = "StyleDistance/styledistance"
# Appendix F.2 snapshot; identical to the current `main` commit on the Hub (checked 2026-11-17).
STYLE_MODEL_REVISION = "b7df5f0b0480773c097ba3121d83ca32b71015ca"
STYLE_EMBEDDING_DIM = 768
# Appendix F.2: up to 1,000 sentence vectors per group before computing MMD.
MMD_MAX_PER_GROUP = 1000
MIN_ROWS_FOR_UNBIASED_MMD = 2
DEFAULT_COV_DDOF = 1
DEFAULT_STYLE_BATCH_SIZE = 32
DEFAULT_STYLE_DTYPE = "float32"


def cosine_distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance 1 - cos(a_i, b_j), shape (len(a), len(b))."""
    ua = l2_normalize_rows(check_matrix(a, "a"))
    ub = l2_normalize_rows(check_matrix(b, "b"))
    if ua.shape[1] != ub.shape[1]:
        raise ValueError(f"dimension mismatch: {ua.shape[1]} vs {ub.shape[1]}")
    # Clip tiny negative values from floating-point error (cos slightly above 1).
    return np.clip(1.0 - ua @ ub.T, 0.0, 2.0)


def median_heuristic_bandwidth(vectors: np.ndarray, include_self_pairs: bool = False) -> float:
    """sigma = median pairwise cosine distance among `vectors`.

    Args:
        vectors: Combined (human + model) sample, shape (n, dim), n >= 2.
        include_self_pairs: If False (default), use distinct pairs i < j. If True, use all
            n * n entries, including the zero diagonal.

    Raises:
        ValueError: If the median distance is zero (the kernel would be undefined).
    """
    x = check_matrix(vectors, "vectors", min_rows=2)
    d = cosine_distance_matrix(x, x)
    values = d.ravel() if include_self_pairs else d[np.triu_indices(x.shape[0], k=1)]
    sigma = float(np.median(values))
    if sigma == 0.0:
        raise ValueError("median pairwise distance is zero; bandwidth undefined")
    return sigma


def rbf_cosine_kernel(a: np.ndarray, b: np.ndarray, sigma: float) -> np.ndarray:
    """k(x, y) = exp(-d_cos(x, y)^2 / (2 sigma^2)) for all pairs."""
    if not sigma > 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    d = cosine_distance_matrix(a, b)
    return np.exp(-(d**2) / (2.0 * sigma**2))


@dataclass(frozen=True)
class MMDResult:
    """Unbiased MMD^2 between two sets of sentence embeddings.

    Attributes:
        mmd2: Unbiased MMD^2 estimate; can be slightly negative when the sets are alike.
        sigma: Kernel bandwidth used.
        n_human: Number of human vectors used (after subsampling).
        n_model: Number of model vectors used (after subsampling).
    """

    mmd2: float
    sigma: float
    n_human: int
    n_model: int


def mmd2_unbiased(
    human: np.ndarray,
    model: np.ndarray,
    sigma: float | None = None,
    include_self_pairs: bool = False,
) -> MMDResult:
    """Unbiased MMD^2 (Appendix G) with the RBF-on-cosine-distance kernel (Appendix F.2).

    Args:
        human: Human sentence embeddings, shape (n, dim), n >= 2.
        model: Model sentence embeddings, shape (k, dim), k >= 2.
        sigma: Bandwidth; if None, the median heuristic over the combined vectors.
        include_self_pairs: Passed to `median_heuristic_bandwidth` when sigma is None.
    """
    h = check_matrix(human, "human", min_rows=MIN_ROWS_FOR_UNBIASED_MMD)
    m = check_matrix(model, "model", min_rows=MIN_ROWS_FOR_UNBIASED_MMD)
    if h.shape[1] != m.shape[1]:
        raise ValueError(f"dimension mismatch: human {h.shape[1]} vs model {m.shape[1]}")
    if sigma is None:
        sigma = median_heuristic_bandwidth(np.vstack([h, m]), include_self_pairs=include_self_pairs)
    n, k = h.shape[0], m.shape[0]
    k_hh = rbf_cosine_kernel(h, h, sigma)
    k_mm = rbf_cosine_kernel(m, m, sigma)
    k_hm = rbf_cosine_kernel(h, m, sigma)
    term_hh = (k_hh.sum() - np.trace(k_hh)) / (n * (n - 1))
    term_mm = (k_mm.sum() - np.trace(k_mm)) / (k * (k - 1))
    term_hm = 2.0 * k_hm.sum() / (n * k)
    return MMDResult(mmd2=float(term_hh + term_mm - term_hm), sigma=float(sigma), n_human=n, n_model=k)


def subsample_rows(x: np.ndarray, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Up to `max_rows` rows drawn uniformly without replacement (all rows if fewer)."""
    if max_rows < 1:
        raise ValueError(f"max_rows must be >= 1, got {max_rows}")
    if x.shape[0] <= max_rows:
        return x
    return x[np.sort(rng.choice(x.shape[0], size=max_rows, replace=False))]


def style_mmd2(
    human_sentences: np.ndarray,
    model_sentences: np.ndarray,
    seed: int,
    max_per_group: int = MMD_MAX_PER_GROUP,
    include_self_pairs: bool = False,
) -> MMDResult:
    """The paper's style MMD: subsample each group, then unbiased MMD^2 with median bandwidth.

    Args:
        human_sentences: Sentence-level style embeddings pooled from all human
            continuations being compared, shape (n, 768).
        model_sentences: Sentence-level style embeddings pooled from the model's
            continuations, shape (k, 768).
        seed: Seed for subsampling.
        max_per_group: Maximum vectors per group (paper: 1,000).
        include_self_pairs: Median-heuristic variant (see `median_heuristic_bandwidth`).
    """
    h = check_matrix(human_sentences, "human_sentences", min_rows=MIN_ROWS_FOR_UNBIASED_MMD)
    m = check_matrix(model_sentences, "model_sentences", min_rows=MIN_ROWS_FOR_UNBIASED_MMD)
    rng = np.random.default_rng(seed)
    h_sub = subsample_rows(h, max_per_group, rng)
    m_sub = subsample_rows(m, max_per_group, rng)
    return mmd2_unbiased(h_sub, m_sub, sigma=None, include_self_pairs=include_self_pairs)


def continuation_centroid(sentence_embeddings: np.ndarray) -> np.ndarray:
    """Arithmetic mean of one continuation's sentence embeddings; not re-normalized (F.2)."""
    return check_matrix(sentence_embeddings, "sentence_embeddings").mean(axis=0)


def across_story_variance(continuations: Sequence[np.ndarray], ddof: int = DEFAULT_COV_DDOF) -> float:
    """V = tr(Cov(continuation centroids)) over a SET of continuations from one source.

    Args:
        continuations: One (n_sentences_i, dim) array per continuation. In the paper the set
            holds every (story, cut point, sample) continuation of one source/stage.
        ddof: Covariance degrees-of-freedom correction (1 = sample, 0 = population).

    Returns:
        Trace of the covariance matrix of the centroids (sum of per-dimension variances).
    """
    if isinstance(continuations, np.ndarray):
        raise TypeError("pass a sequence of per-continuation (n_i, dim) arrays, not one stacked array")
    if len(continuations) < ddof + 1 or len(continuations) < 2:
        raise ValueError(f"need at least {max(2, ddof + 1)} continuations, got {len(continuations)}")
    centroids = np.vstack([continuation_centroid(c) for c in continuations])
    return float(np.sum(np.var(centroids, axis=0, ddof=ddof)))


def relative_across_story_variance(
    model_continuations: Sequence[np.ndarray],
    human_continuations: Sequence[np.ndarray],
    ddof: int = DEFAULT_COV_DDOF,
) -> float:
    """V_m^rel = V_m / V_human: below 1 means less story-to-story variation than humans."""
    v_h = across_story_variance(human_continuations, ddof=ddof)
    if v_h == 0.0:
        raise ValueError("human across-story variance is zero; ratio undefined")
    return across_story_variance(model_continuations, ddof=ddof) / v_h


def make_styledistance_embedder(
    model_id: str = STYLE_MODEL_ID,
    revision: str = STYLE_MODEL_REVISION,
    device: str = "cpu",
    batch_size: int = DEFAULT_STYLE_BATCH_SIZE,
    dtype: str = DEFAULT_STYLE_DTYPE,
) -> EmbedFn:
    """Load StyleDistance as a SentenceTransformer and return a sentence-embedding function.

    Encodes with normalize_embeddings=True as in Appendix F.2. A sentence longer than the
    model's max_seq_length raises an error instead of being silently truncated.

    Args:
        model_id: HuggingFace model id.
        revision: Exact commit hash to load.
        device: Torch device string.
        batch_size: Sentences per forward pass.
        dtype: Torch dtype name for computation ("float32" default; see module docstring).
    """
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_id, revision=revision, device=device, model_kwargs={"dtype": getattr(torch, dtype)}
    )
    actual = next(model.parameters()).dtype
    if actual != getattr(torch, dtype):
        raise RuntimeError(f"StyleDistance loaded as {actual}, expected {dtype}")
    max_len = model.max_seq_length

    def embed(sentences: Sequence[str]) -> np.ndarray:
        sents = check_sentences(sentences)
        lengths = [len(ids) for ids in model.tokenizer(sents)["input_ids"]]
        too_long = [i for i, n in enumerate(lengths) if n > max_len]
        if too_long:
            raise ValueError(f"sentences {too_long} exceed {max_len} tokens; refusing to truncate")
        emb = model.encode(sents, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True)
        return check_matrix(emb, "style embeddings", n_cols=STYLE_EMBEDDING_DIM).astype(np.float64)

    return embed
