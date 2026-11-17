"""Tests for swf.metrics.affect with hand-computed values."""

import numpy as np
import pytest

from swf.metrics.affect import (
    CHARGE_DEFINITIONS,
    GOEMOTIONS_LABELS,
    MAIN_FAMILIES,
    ROBUSTNESS_FAMILIES,
    _check_mapping,
    affect_profile,
    affective_charge,
    family_prevalence,
    top1_labels,
)


def one_hot_scores(labels: list[str], peak: float = 0.9, base: float = 0.01) -> np.ndarray:
    """Scores whose argmax is the given label for each row."""
    s = np.full((len(labels), len(GOEMOTIONS_LABELS)), base)
    for i, label in enumerate(labels):
        s[i, GOEMOTIONS_LABELS.index(label)] = peak
    return s


# 10 sentences: 2 surprise-curiosity, 3 conflict, 1 fear, 1 sadness, 1 joy, 2 neutral.
LABELS = ["surprise", "curiosity", "anger", "disgust", "annoyance", "fear", "sadness", "joy", "neutral", "neutral"]


def test_mappings_cover_all_28_labels_once():
    assert len(GOEMOTIONS_LABELS) == 28
    _check_mapping(MAIN_FAMILIES)
    _check_mapping(ROBUSTNESS_FAMILIES)
    with pytest.raises(ValueError):
        _check_mapping({"x": GOEMOTIONS_LABELS[:-1]})
    with pytest.raises(ValueError):
        _check_mapping({"x": GOEMOTIONS_LABELS, "y": ("neutral",)})


def test_main_mapping_matches_table_9():
    assert set(MAIN_FAMILIES["surprise_curiosity"]) == {"confusion", "curiosity", "realization", "surprise"}
    assert set(MAIN_FAMILIES["conflict"]) == {"anger", "annoyance", "disapproval", "disgust"}
    assert MAIN_FAMILIES["neutral"] == ("neutral",)
    assert len(MAIN_FAMILIES["other"]) == 19


def test_top1_and_main_prevalence():
    s = one_hot_scores(LABELS)
    assert top1_labels(s) == LABELS
    prev = family_prevalence(s)
    assert prev == pytest.approx({"surprise_curiosity": 0.2, "conflict": 0.3, "neutral": 0.2, "other": 0.3})
    assert sum(prev.values()) == pytest.approx(1.0)


def test_robustness_prevalence():
    prev = family_prevalence(one_hot_scores(LABELS), ROBUSTNESS_FAMILIES)
    expected = {
        "surprise_curiosity": 0.2,
        "conflict": 0.3,
        "threat_anxiety": 0.1,
        "neutral": 0.2,
        "sadness_loss": 0.1,
        "warmth_affiliation": 0.1,  # joy
        "other": 0.0,
    }
    assert prev == pytest.approx(expected)
    assert sum(prev.values()) == pytest.approx(1.0)


def test_charge_definitions():
    s = one_hot_scores(LABELS)
    assert affective_charge(s, "main") == pytest.approx(0.5)
    assert affective_charge(s, "threat_inclusive") == pytest.approx(0.6)  # + fear
    assert affective_charge(s, "expanded") == pytest.approx(0.8)  # + sadness + joy
    assert CHARGE_DEFINITIONS["main"] < CHARGE_DEFINITIONS["threat_inclusive"] < CHARGE_DEFINITIONS["expanded"]
    with pytest.raises(ValueError):
        affective_charge(s, "made_up")


def test_soft_prevalence_hand_computed():
    # One sentence: neutral 0.6, anger 0.2, surprise 0.2 (sum 1). Second: neutral 1, joy 1 (normalized to 0.5 each).
    s = np.zeros((2, 28))
    s[0, GOEMOTIONS_LABELS.index("neutral")] = 0.6
    s[0, GOEMOTIONS_LABELS.index("anger")] = 0.2
    s[0, GOEMOTIONS_LABELS.index("surprise")] = 0.2
    s[1, GOEMOTIONS_LABELS.index("neutral")] = 1.0
    s[1, GOEMOTIONS_LABELS.index("joy")] = 1.0  # normalized to 0.5 / 0.5
    prev = family_prevalence(s, method="soft")
    assert prev == pytest.approx({"surprise_curiosity": 0.1, "conflict": 0.1, "neutral": 0.55, "other": 0.25})
    assert affective_charge(s, "main", method="soft") == pytest.approx(0.2)
    # Top-1: row 0 is neutral; row 1 is a tie and argmax picks the earlier label, joy.
    assert top1_labels(s) == ["neutral", "joy"]


def test_soft_rejects_logits_and_zero_rows():
    with pytest.raises(ValueError):
        family_prevalence(-np.ones((1, 28)), method="soft")
    with pytest.raises(ValueError):
        family_prevalence(np.zeros((1, 28)), method="soft")


def test_score_shape_validation():
    with pytest.raises(ValueError):
        family_prevalence(np.ones((3, 27)))
    with pytest.raises(ValueError):
        family_prevalence(np.ones(28))
    with pytest.raises(ValueError):
        family_prevalence(np.ones((0, 28)))


def test_affect_profile_with_fake_classifier():
    sents = [f"Sentence {i}." for i in range(len(LABELS))]

    def fake_score(sentences):
        return one_hot_scores(LABELS[: len(sentences)])

    res = affect_profile(sents, fake_score)
    assert res.n_sentences == 10
    assert res.top1 == LABELS
    assert res.charge["main"] == pytest.approx(res.prevalence["surprise_curiosity"] + res.prevalence["conflict"])
    assert sum(res.prevalence_robustness.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        affect_profile(sents, lambda s: one_hot_scores(LABELS[:3]))
    with pytest.raises(ValueError):
        affect_profile([], fake_score)
