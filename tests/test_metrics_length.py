"""Tests for swf.metrics.length."""

import numpy as np
import pytest

from swf.metrics.length import residualize_by_length


def test_residualize_hand_computed():
    # T = 1,2,3; q = 1,3,2 -> beta 0.5, alpha 1; fitted 1.5,2,2.5; resid -.5,1,-.5; + mean 2
    out = residualize_by_length(np.array([1.0, 3.0, 2.0]), np.array([1, 2, 3]))
    np.testing.assert_allclose(out, [1.5, 3.0, 1.5])


def test_residualize_removes_exact_linear_trend_and_keeps_mean():
    t = np.array([5, 10, 20, 40])
    q = 0.1 + 0.01 * t
    out = residualize_by_length(q, t)
    np.testing.assert_allclose(out, np.full(4, q.mean()))
    assert out.mean() == pytest.approx(q.mean())


def test_residualize_validation():
    with pytest.raises(ValueError):
        residualize_by_length(np.array([1.0, 2.0]), np.array([3, 3]))
    with pytest.raises(ValueError):
        residualize_by_length(np.array([1.0]), np.array([1]))
    with pytest.raises(ValueError):
        residualize_by_length(np.array([1.0, 2.0]), np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        residualize_by_length(np.array([1.0, np.nan]), np.array([1, 2]))
