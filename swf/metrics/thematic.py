"""Thematic motion: unevenness of sentence-to-sentence semantic jumps (Li et al., 2026).

Paper definitions (arXiv:2605.27878v2):
    Appendix G, "Thematic motion": Delta_t = d(z_t, z_{t-1}), t = 2..T, "where d is L2
    distance for the main analyses. Cosine-distance variants are reported as robustness
    checks." CV_theme = sd(Delta_2..Delta_T) / mean(Delta_2..Delta_T).
    Appendix F.1: sentences are encoded with text-embedding-3-large, dimensions=3072, and
    "Returned embeddings are L2-normalized before storage".
    Appendix I.1: "permute sentence order 200 times, recomputing CV on every permutation";
    the excess Delta is observed CV minus the shuffled null.

Ambiguities and the defaults chosen here:
    * "sd" is not specified as sample or population. Default ddof=1 (sample SD, the usual
      meaning of "sd"); pass ddof=0 for the population SD.
    * The shuffle-null value is reported per continuation but its summary over the 200
      permutations is not named. Default: the mean of the permuted CVs ("median" available).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from swf.metrics._checks import EmbedFn, check_matrix, check_sentences, embed_checked, l2_normalize_rows

# Appendix F.1: model route used through an OpenAI-compatible (OpenRouter) endpoint.
THEME_EMBEDDING_MODEL = "text-embedding-3-large"
THEME_EMBEDDING_MODEL_OPENROUTER = "openai/text-embedding-3-large"
THEME_EMBEDDING_DIMENSIONS = 3072
# Appendix I.1: number of within-continuation permutations.
SHUFFLE_NULL_PERMUTATIONS = 200
# A CV needs at least two jumps, i.e. three sentences.
MIN_SENTENCES_FOR_CV = 3
# OpenAI accepts at most 2048 inputs per embeddings request; stay well below it.
DEFAULT_EMBED_BATCH_SIZE = 256
DEFAULT_SD_DDOF = 1

Distance = Literal["l2", "cosine"]
NullStatistic = Literal["mean", "median"]


def jump_sizes(embeddings: np.ndarray, distance: Distance = "l2", normalize: bool = True) -> np.ndarray:
    """Distances between consecutive sentence embeddings, Delta_2..Delta_T.

    Args:
        embeddings: Sentence embeddings in story order, shape (T, dim), T >= 2.
        distance: "l2" (paper's main analysis) or "cosine" (paper's robustness variant,
            1 - cosine similarity).
        normalize: L2-normalize each row first, as the paper does before storage (F.1).
            Cosine distance does not depend on this; L2 distance does.

    Returns:
        Array of T - 1 jump sizes.
    """
    z = check_matrix(embeddings, "embeddings", min_rows=2)
    if normalize:
        z = l2_normalize_rows(z)
    prev, curr = z[:-1], z[1:]
    if distance == "l2":
        return np.linalg.norm(curr - prev, axis=1)
    if distance == "cosine":
        unit_prev, unit_curr = l2_normalize_rows(prev), l2_normalize_rows(curr)
        return 1.0 - np.sum(unit_prev * unit_curr, axis=1)
    raise ValueError(f"unknown distance {distance!r}; use 'l2' or 'cosine'")


def coefficient_of_variation(values: np.ndarray, ddof: int = DEFAULT_SD_DDOF) -> float:
    """sd(values) / mean(values).

    Args:
        values: 1-D array with at least ddof + 1 entries (and at least 2).
        ddof: Delta degrees of freedom for the SD (1 = sample SD, 0 = population SD).

    Raises:
        ValueError: If there are too few values or the mean is zero.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size < max(2, ddof + 1):
        raise ValueError(f"need a 1-D array of at least {max(2, ddof + 1)} values, got shape {v.shape}")
    mean = float(np.mean(v))
    if mean == 0.0:
        raise ValueError("CV undefined: mean jump size is zero (all sentences embed identically)")
    return float(np.std(v, ddof=ddof)) / mean


@dataclass(frozen=True)
class ThematicResult:
    """Thematic motion of one continuation.

    Attributes:
        cv: sd / mean of the jump sizes (CV_theme, Appendix G).
        mean_jump: Mean jump size (the CV denominator; Appendix I.2 reports it).
        sd_jump: SD of jump sizes (the CV numerator).
        n_sentences: Number of sentences T.
        distance: Distance used ("l2" or "cosine").
        ddof: SD degrees-of-freedom correction used.
    """

    cv: float
    mean_jump: float
    sd_jump: float
    n_sentences: int
    distance: str
    ddof: int


def thematic_cv_from_embeddings(
    embeddings: np.ndarray,
    distance: Distance = "l2",
    ddof: int = DEFAULT_SD_DDOF,
    normalize: bool = True,
) -> ThematicResult:
    """Thematic motion from precomputed sentence embeddings (shape (T, dim), T >= 3)."""
    z = check_matrix(embeddings, "embeddings", min_rows=MIN_SENTENCES_FOR_CV)
    jumps = jump_sizes(z, distance=distance, normalize=normalize)
    return ThematicResult(
        cv=coefficient_of_variation(jumps, ddof=ddof),
        mean_jump=float(np.mean(jumps)),
        sd_jump=float(np.std(jumps, ddof=ddof)),
        n_sentences=z.shape[0],
        distance=distance,
        ddof=ddof,
    )


def thematic_motion(
    sentences: Sequence[str],
    embed_fn: EmbedFn,
    distance: Distance = "l2",
    ddof: int = DEFAULT_SD_DDOF,
    normalize: bool = True,
) -> ThematicResult:
    """Thematic motion of one continuation.

    Args:
        sentences: The continuation's sentences in order (at least 3).
        embed_fn: Maps sentences to an (n, dim) array; the paper uses text-embedding-3-large
            (see `make_openai_embedder`).
        distance: "l2" (main) or "cosine" (robustness).
        ddof: SD degrees-of-freedom correction.
        normalize: L2-normalize embeddings before computing distances (paper: yes).
    """
    sents = check_sentences(sentences, min_count=MIN_SENTENCES_FOR_CV)
    emb = embed_checked(sents, embed_fn, "thematic embeddings")
    return thematic_cv_from_embeddings(emb, distance=distance, ddof=ddof, normalize=normalize)


@dataclass(frozen=True)
class ShuffleNullResult:
    """Within-continuation shuffle null (Appendix I.1).

    Attributes:
        observed_cv: CV in the original sentence order.
        null_cv: Summary (mean or median) of the CVs of the permuted orders.
        excess: observed_cv - null_cv (the paper's Delta, "ordered-rhythm excess").
        permuted_cvs: CV of every permutation, in the order drawn.
        null_statistic: "mean" or "median".
    """

    observed_cv: float
    null_cv: float
    excess: float
    permuted_cvs: np.ndarray
    null_statistic: str


def shuffle_null(
    embeddings: np.ndarray,
    seed: int,
    n_permutations: int = SHUFFLE_NULL_PERMUTATIONS,
    distance: Distance = "l2",
    ddof: int = DEFAULT_SD_DDOF,
    normalize: bool = True,
    null_statistic: NullStatistic = "mean",
) -> ShuffleNullResult:
    """Compare the observed CV with CVs of random sentence orders of the same continuation.

    The embeddings are held fixed; only their order is permuted (Appendix I.1).

    Args:
        embeddings: Sentence embeddings in story order, shape (T, dim), T >= 3.
        seed: Seed for the permutation generator (the paper does not report one).
        n_permutations: Number of random permutations (paper: 200).
        distance: "l2" or "cosine".
        ddof: SD degrees-of-freedom correction.
        normalize: L2-normalize rows first.
        null_statistic: How to summarize the permuted CVs: "mean" (default) or "median".
    """
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")
    z = check_matrix(embeddings, "embeddings", min_rows=MIN_SENTENCES_FOR_CV)
    if normalize:
        z = l2_normalize_rows(z)
    observed = thematic_cv_from_embeddings(z, distance=distance, ddof=ddof, normalize=False).cv
    rng = np.random.default_rng(seed)
    permuted = np.empty(n_permutations, dtype=np.float64)
    for i in range(n_permutations):
        order = rng.permutation(z.shape[0])
        permuted[i] = thematic_cv_from_embeddings(z[order], distance=distance, ddof=ddof, normalize=False).cv
    if null_statistic == "mean":
        null = float(np.mean(permuted))
    elif null_statistic == "median":
        null = float(np.median(permuted))
    else:
        raise ValueError(f"unknown null_statistic {null_statistic!r}; use 'mean' or 'median'")
    return ShuffleNullResult(
        observed_cv=observed,
        null_cv=null,
        excess=observed - null,
        permuted_cvs=permuted,
        null_statistic=null_statistic,
    )


def make_openai_embedder(
    client: Any,
    model: str = THEME_EMBEDDING_MODEL,
    dimensions: int = THEME_EMBEDDING_DIMENSIONS,
    batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
) -> Callable[[Sequence[str]], np.ndarray]:
    """Wrap an OpenAI-compatible client as an embedding function.

    The paper (F.1) called `openai/text-embedding-3-large` through OpenRouter with
    dimensions=3072. With the OpenAI API directly, the model name is
    "text-embedding-3-large"; with OpenRouter pass `THEME_EMBEDDING_MODEL_OPENROUTER`.
    No date-versioned snapshot exists, so results may drift if the provider updates
    the model. This function makes paid API calls when the returned function is used.

    Args:
        client: An object with `client.embeddings.create(model=, input=, dimensions=)`
            returning a response whose `.data` items have `.index` and `.embedding`
            (e.g. `openai.OpenAI()`).
        model: Embedding model name.
        dimensions: Requested embedding size.
        batch_size: Sentences per request.

    Returns:
        A function mapping sentences to an (n, dimensions) float64 array, rows in input order.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    def embed(sentences: Sequence[str]) -> np.ndarray:
        sents = check_sentences(sentences)
        rows: list[np.ndarray] = []
        for start in range(0, len(sents), batch_size):
            batch = sents[start : start + batch_size]
            response = client.embeddings.create(model=model, input=batch, dimensions=dimensions)
            items = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise ValueError(f"embedding response indices do not match the {len(batch)} inputs")
            for item in items:
                vec = np.asarray(item.embedding, dtype=np.float64)
                if vec.shape != (dimensions,):
                    raise ValueError(f"expected embedding of size {dimensions}, got {vec.shape}")
                rows.append(vec)
        return np.vstack(rows)

    return embed
