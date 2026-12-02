"""Holm correction and bootstrap interval of scripts/analyze_scores.py."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "az", Path(__file__).resolve().parents[1] / "scripts" / "analyze_scores.py"
)
az = importlib.util.module_from_spec(spec)
spec.loader.exec_module(az)


def test_holm_matches_hand_computation():
    # p = 0.01, 0.04, 0.03 -> sorted 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.03, 0.06, 0.06
    assert np.allclose(az.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert az.holm([0.9, 0.9]) == [1.0, 1.0]


def test_bootstrap_interval_covers_the_mean_and_pools_authors():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 1.0, 52), rng.normal(3.0, 1.0, 52)
    low, high = az.bootstrap_ci([a, b], np.random.default_rng(1))
    assert low < np.concatenate([a, b]).mean() < high
    low1, high1 = az.bootstrap_ci([a], np.random.default_rng(1))
    assert low1 < a.mean() < high1 and high1 < 2.0
