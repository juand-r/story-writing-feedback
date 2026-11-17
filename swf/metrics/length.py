"""Length residualization (Li et al., arXiv:2605.27878v2, Appendix G).

Paper: "For length-sensitive metrics, we fit q_i = alpha + beta T_i + eps_i, where q_i is
the raw metric for continuation i and T_i is realized sentence length. We compare stages
using q_i^res = eps_hat_i + q_bar."

Ambiguities left to the caller:
    * "Realized sentence length": Appendix H.1 and Table 15 use the number of sentences in
      the continuation, so pass sentence counts by default; any other length works too.
    * Which continuations the regression is fit on (all stages pooled, or each stage
      separately) is not stated. This function fits on exactly the values it is given;
      the caller chooses the pool. q_bar is the mean of those values.
    * Which metrics count as "length-sensitive" is not listed.
"""

import numpy as np


def residualize_by_length(values: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Remove the linear effect of length from a metric while keeping its scale.

    Args:
        values: Raw metric q_i, one per continuation.
        lengths: Realized length T_i of the same continuations.

    Returns:
        q_i^res = (q_i - alpha_hat - beta_hat * T_i) + mean(q), OLS fit.

    Raises:
        ValueError: On shape mismatch, non-finite input, fewer than 2 items, or constant length.
    """
    q = np.asarray(values, dtype=np.float64)
    t = np.asarray(lengths, dtype=np.float64)
    if q.ndim != 1 or t.shape != q.shape:
        raise ValueError(f"values and lengths must be 1-D and the same shape, got {q.shape} and {t.shape}")
    if q.size < 2:
        raise ValueError("need at least 2 continuations to fit a regression")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(t))):
        raise ValueError("values and lengths must be finite")
    t_centered = t - t.mean()
    ss_t = float(np.sum(t_centered**2))
    if ss_t == 0.0:
        raise ValueError("all lengths are equal; the slope is undefined")
    beta = float(np.sum(t_centered * (q - q.mean()))) / ss_t
    alpha = q.mean() - beta * t.mean()
    residuals = q - (alpha + beta * t)
    return residuals + q.mean()
