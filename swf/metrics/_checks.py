"""Input validation shared by the metric modules. Every check raises on bad input."""

from collections.abc import Callable, Sequence

import numpy as np

# A function that maps a list of sentences to an (n_sentences, dim) float array.
EmbedFn = Callable[[Sequence[str]], np.ndarray]


def check_sentences(sentences: Sequence[str], min_count: int = 1) -> list[str]:
    """Check that `sentences` is a list of non-empty strings with at least `min_count` items.

    Args:
        sentences: The sentences of one continuation, in order.
        min_count: Minimum number of sentences required.

    Returns:
        The sentences as a list.

    Raises:
        TypeError: If `sentences` is a bare string or contains non-strings.
        ValueError: If there are too few sentences or one is empty/whitespace.
    """
    if isinstance(sentences, str):
        raise TypeError("sentences must be a sequence of strings, not a single string")
    out = list(sentences)
    for i, s in enumerate(out):
        if not isinstance(s, str):
            raise TypeError(f"sentence {i} is {type(s).__name__}, expected str")
        if not s.strip():
            raise ValueError(f"sentence {i} is empty or whitespace")
    if len(out) < min_count:
        raise ValueError(f"need at least {min_count} sentences, got {len(out)}")
    return out


def check_matrix(x: np.ndarray, name: str, min_rows: int = 1, n_cols: int | None = None) -> np.ndarray:
    """Check that `x` is a finite 2-D float array with enough rows.

    Args:
        x: Array to check.
        name: Name used in error messages.
        min_rows: Minimum number of rows.
        n_cols: Required number of columns, or None for any.

    Returns:
        `x` as a float64 array.

    Raises:
        ValueError: If `x` is not 2-D, has too few rows, wrong width, or non-finite values.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n, dim), got shape {arr.shape}")
    if arr.shape[0] < min_rows:
        raise ValueError(f"{name} needs at least {min_rows} rows, got {arr.shape[0]}")
    if n_cols is not None and arr.shape[1] != n_cols:
        raise ValueError(f"{name} must have {n_cols} columns, got {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf")
    return arr


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    """Divide each row by its Euclidean norm.

    Raises:
        ValueError: If any row has zero norm (it has no direction).
    """
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("cannot L2-normalize a zero vector")
    return x / norms


def embed_checked(sentences: list[str], embed_fn: EmbedFn, name: str) -> np.ndarray:
    """Call `embed_fn` and check that it returned one finite row per sentence."""
    emb = check_matrix(embed_fn(sentences), name)
    if emb.shape[0] != len(sentences):
        raise ValueError(f"{name}: embed_fn returned {emb.shape[0]} rows for {len(sentences)} sentences")
    return emb
