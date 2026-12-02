"""The block-sum MMD of scripts/analyze_style.py equals swf.metrics.style.mmd2_unbiased on all sentences."""

import importlib.util
from pathlib import Path

import numpy as np

from swf.metrics.style import across_story_variance, mmd2_unbiased

spec = importlib.util.spec_from_file_location(
    "st", Path(__file__).resolve().parents[1] / "scripts" / "analyze_style.py"
)
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def random_texts(rng, n, dim=16):
    return [rng.normal(size=(rng.integers(3, 9), dim)) for _ in range(n)]


def test_block_sum_mmd_equals_direct_computation():
    rng = np.random.default_rng(0)
    a, b, h = random_texts(rng, 6), random_texts(rng, 6), random_texts(rng, 6)
    texts = a + b + h
    sigma = 0.7
    m = st.block_sums(texts, sigma)
    lengths = np.array([len(t) for t in texts], dtype=float)
    hi = np.r_[np.zeros(12), np.ones(6)]
    for x, group in ((np.r_[np.ones(6), np.zeros(12)], a), (np.r_[np.zeros(6), np.ones(6), np.zeros(6)], b)):
        direct = mmd2_unbiased(np.vstack(h), np.vstack(group), sigma=sigma).mmd2
        assert np.isclose(st.mmd2(m, lengths, hi, x)[0], direct)
    # a swapped assignment equals the direct computation on the swapped groups
    swap = np.array([True, False, True, False, False, True])
    mixed = [bb if s else aa for aa, bb, s in zip(a, b, swap, strict=True)]
    x = np.r_[~swap, swap, np.zeros(6, bool)].astype(float)
    assert np.isclose(st.mmd2(m, lengths, hi, x)[0], mmd2_unbiased(np.vstack(h), np.vstack(mixed), sigma=sigma).mmd2)


def test_variance_matches_the_metric():
    rng = np.random.default_rng(1)
    texts = random_texts(rng, 7)
    centroids = np.array([t.mean(axis=0) for t in texts])
    assert np.isclose(st.variance(centroids), across_story_variance(texts))
