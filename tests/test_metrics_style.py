"""Tests for swf.metrics.style with hand-computed values."""

import math

import numpy as np
import pytest

from swf.metrics.style import (
    across_story_variance,
    continuation_centroid,
    cosine_distance_matrix,
    median_heuristic_bandwidth,
    mmd2_unbiased,
    rbf_cosine_kernel,
    relative_across_story_variance,
    style_mmd2,
    subsample_rows,
)

E1, E2, E3 = np.eye(3)


def test_cosine_distance_and_kernel():
    d = cosine_distance_matrix(np.array([E1, 2 * E1]), np.array([E1, E2]))
    np.testing.assert_allclose(d, [[0.0, 1.0], [0.0, 1.0]], atol=1e-12)
    k = rbf_cosine_kernel(np.array([E1]), np.array([E2]), sigma=1.0)
    assert k[0, 0] == pytest.approx(math.exp(-0.5))
    with pytest.raises(ValueError):
        rbf_cosine_kernel(np.array([E1]), np.array([E2]), sigma=0.0)


def test_median_heuristic_hand_computed():
    v = (E1 + E2) / math.sqrt(2)
    # distances: e1-e2 = 1, e1-v = e2-v = 1 - 1/sqrt(2) -> median 1 - 1/sqrt(2)
    assert median_heuristic_bandwidth(np.array([E1, E2, v])) == pytest.approx(1 - 1 / math.sqrt(2))
    # with the 3 zero self-distances: 9 values {0,0,0,a,a,a,a,1,1} -> median a
    assert median_heuristic_bandwidth(np.array([E1, E2, v]), include_self_pairs=True) == pytest.approx(
        1 - 1 / math.sqrt(2)
    )
    with pytest.raises(ValueError):
        median_heuristic_bandwidth(np.array([E1, E1, 3 * E1]))


def test_mmd2_hand_computed():
    # H = {e1, e2}, M = {e1, e3}, sigma = 1, a = exp(-1/2).
    # within H = a, within M = a, cross = (1 + 3a) / 2  ->  MMD^2 = (a - 1) / 2
    a = math.exp(-0.5)
    res = mmd2_unbiased(np.array([E1, E2]), np.array([E1, E3]), sigma=1.0)
    assert res.mmd2 == pytest.approx((a - 1) / 2)
    assert (res.n_human, res.n_model, res.sigma) == (2, 2, 1.0)


def test_mmd2_identical_sets_near_zero_and_separated_sets_positive():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(200, 16))
    same = mmd2_unbiased(h, h)
    # For identical sets the unbiased estimate is 2 (A - 1) / n, slightly negative and O(1/n).
    assert -0.02 < same.mmd2 <= 0.0
    center_a = np.zeros(16)
    center_a[0] = 5.0
    center_b = np.zeros(16)
    center_b[1] = 5.0
    sep = mmd2_unbiased(center_a + rng.normal(size=(50, 16)), center_b + rng.normal(size=(50, 16)))
    assert sep.mmd2 > 0.5


def test_mmd2_is_unbiased_under_the_null():
    # Many small draws from the same distribution, fixed sigma: the unbiased estimator averages
    # to ~0, while the biased (V-statistic) version is clearly positive.
    rng = np.random.default_rng(42)
    reps, n, dim, sigma = 3000, 4, 5, 0.5
    unbiased, biased = [], []
    for _ in range(reps):
        h, m = rng.normal(size=(n, dim)), rng.normal(size=(n, dim))
        unbiased.append(mmd2_unbiased(h, m, sigma=sigma).mmd2)
        k_hh, k_mm, k_hm = (rbf_cosine_kernel(x, y, sigma) for x, y in ((h, h), (m, m), (h, m)))
        biased.append(k_hh.mean() + k_mm.mean() - 2 * k_hm.mean())
    se = np.std(unbiased) / math.sqrt(reps)
    assert abs(np.mean(unbiased)) < 4 * se
    assert np.mean(biased) > 10 * se


def test_mmd2_input_validation():
    with pytest.raises(ValueError):
        mmd2_unbiased(np.array([E1]), np.array([E1, E2]), sigma=1.0)
    with pytest.raises(ValueError):
        mmd2_unbiased(np.array([E1, E2]), np.ones((2, 4)), sigma=1.0)


def test_style_mmd2_subsamples_and_is_reproducible():
    rng = np.random.default_rng(3)
    h, m = rng.normal(size=(30, 8)), rng.normal(size=(25, 8))
    a = style_mmd2(h, m, seed=11, max_per_group=10)
    b = style_mmd2(h, m, seed=11, max_per_group=10)
    assert (a.n_human, a.n_model) == (10, 10)
    assert a.mmd2 == b.mmd2
    full = style_mmd2(h, m, seed=11)  # default cap 1000 > group sizes: no subsampling
    assert (full.n_human, full.n_model) == (30, 25)
    assert full.mmd2 == pytest.approx(mmd2_unbiased(h, m).mmd2)
    assert subsample_rows(h, 5, np.random.default_rng(0)).shape == (5, 8)


def test_centroid_not_renormalized():
    np.testing.assert_allclose(continuation_centroid(np.array([E1, E2])), [0.5, 0.5, 0.0])


def test_across_story_variance_hand_computed():
    # Centroids (2,0), (0,2), (1,1): mean (1,1); sample var x = 1, var y = 1 -> trace 2.
    human = [np.array([[1.0, 0.0], [3.0, 0.0]]), np.array([[0.0, 2.0]]), np.array([[0.0, 0.0], [2.0, 2.0]])]
    assert across_story_variance(human) == pytest.approx(2.0)
    assert across_story_variance(human, ddof=0) == pytest.approx(4 / 3)
    model = [c * 0.5 for c in human]  # centroids halved -> variance x 0.25
    assert relative_across_story_variance(model, human) == pytest.approx(0.25)


def test_across_story_variance_validation():
    with pytest.raises(ValueError):
        across_story_variance([np.array([[1.0, 0.0]])])
    with pytest.raises(TypeError):
        across_story_variance(np.ones((3, 2)))
    same = [np.array([[1.0, 1.0]])] * 3
    with pytest.raises(ValueError):
        relative_across_story_variance(same, same)
