"""Affective prevalence: GoEmotions top-1 labels grouped into narrative affect families.

Paper definitions (Li et al., arXiv:2605.27878v2):
    Appendix D: l_s = argmax_j p_{s,j}; f_s = M(l_s) with M the mapping of Table 9;
    Prev_k(c) = (1 / N_c) * sum_{s in c} 1[f_s = k];
    AffectiveCharge(c) = Prev_surprise-curiosity(c) + Prev_conflict(c).
    Appendix C: "we take the highest-scoring label and map it to the corresponding affect
    family; no probability threshold is applied."
    Appendix E: Table 10 robustness mapping (six families + other); Table 12 broader
    charge definitions (threat-inclusive, expanded).
    Appendix E.1: soft-probability rescoring recomputes prevalence "from the archived
    28-dimensional probability vectors, normalized per sentence and summed by family".

SUBSTITUTION: the paper's classifier is SamLowe/roberta-base-go_emotions fine-tuned on a
12,000-sentence literary adaptation set (Appendix C). That fine-tuned model is not released.
We use the public starting checkpoint, SamLowe/roberta-base-go_emotions, unchanged. It was
trained on Reddit comments, so absolute prevalences will differ from the paper's numbers.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from swf.metrics._checks import check_matrix, check_sentences

# Canonical GoEmotions label order (Demszky et al., 2020); matches the id2label order of
# SamLowe/roberta-base-go_emotions. Score matrices must use this column order.
GOEMOTIONS_LABELS: tuple[str, ...] = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)
N_GOEMOTIONS_LABELS = len(GOEMOTIONS_LABELS)

# SUBSTITUTION for the paper's unreleased literary-adapted classifier (see module docstring).
SUBSTITUTE_CLASSIFIER_ID = "SamLowe/roberta-base-go_emotions"
SUBSTITUTE_CLASSIFIER_REVISION = "d75048347613a25d77de8cf6412eaae9fa7b26be"
DEFAULT_CLASSIFIER_BATCH_SIZE = 32

# Family names.
SURPRISE_CURIOSITY = "surprise_curiosity"
CONFLICT = "conflict"
NEUTRAL = "neutral"
OTHER = "other"
THREAT_ANXIETY = "threat_anxiety"
SADNESS_LOSS = "sadness_loss"
WARMTH_AFFILIATION = "warmth_affiliation"

_SURPRISE_CURIOSITY_LABELS = ("confusion", "curiosity", "realization", "surprise")
_CONFLICT_LABELS = ("anger", "annoyance", "disapproval", "disgust")
_THREAT_ANXIETY_LABELS = ("fear", "nervousness")
_SADNESS_LOSS_LABELS = ("sadness", "grief", "disappointment", "remorse")
_WARMTH_AFFILIATION_LABELS = ("admiration", "approval", "caring", "gratitude", "love", "joy")
_HIGH_AROUSAL_POSITIVE_LABELS = ("excitement", "joy", "amusement", "desire")

# Appendix D, Table 9: the four categories of the main analysis.
MAIN_FAMILIES: dict[str, tuple[str, ...]] = {
    SURPRISE_CURIOSITY: _SURPRISE_CURIOSITY_LABELS,
    CONFLICT: _CONFLICT_LABELS,
    NEUTRAL: ("neutral",),
    OTHER: (
        "admiration",
        "amusement",
        "approval",
        "caring",
        "desire",
        "disappointment",
        "embarrassment",
        "excitement",
        "fear",
        "gratitude",
        "grief",
        "joy",
        "love",
        "nervousness",
        "optimism",
        "pride",
        "relief",
        "remorse",
        "sadness",
    ),
}

# Appendix E, Table 10: robustness mapping (six families + residual other).
ROBUSTNESS_FAMILIES: dict[str, tuple[str, ...]] = {
    SURPRISE_CURIOSITY: _SURPRISE_CURIOSITY_LABELS,
    CONFLICT: _CONFLICT_LABELS,
    THREAT_ANXIETY: _THREAT_ANXIETY_LABELS,
    NEUTRAL: ("neutral",),
    SADNESS_LOSS: _SADNESS_LOSS_LABELS,
    WARMTH_AFFILIATION: _WARMTH_AFFILIATION_LABELS,
    OTHER: ("amusement", "desire", "embarrassment", "excitement", "optimism", "pride", "relief"),
}

# Appendix E, Table 12: affective-charge definitions as sets of GoEmotions labels.
# "main" is the main-text AffectiveCharge (surprise-curiosity + conflict).
# "threat_inclusive" additionally includes fear and nervousness.
# "expanded" "further includes sadness/loss and high-arousal positive labels".
_MAIN_CHARGE = frozenset(_SURPRISE_CURIOSITY_LABELS + _CONFLICT_LABELS)
_THREAT_CHARGE = _MAIN_CHARGE | frozenset(_THREAT_ANXIETY_LABELS)
CHARGE_DEFINITIONS: dict[str, frozenset[str]] = {
    "main": _MAIN_CHARGE,
    "threat_inclusive": _THREAT_CHARGE,
    "expanded": _THREAT_CHARGE | frozenset(_SADNESS_LOSS_LABELS + _HIGH_AROUSAL_POSITIVE_LABELS),
}

Method = Literal["top1", "soft"]
# A function that maps sentences to an (n, 28) array of nonnegative label scores in
# GOEMOTIONS_LABELS column order.
ScoreFn = Callable[[Sequence[str]], np.ndarray]


def _check_mapping(mapping: Mapping[str, Sequence[str]]) -> None:
    """Raise unless every GoEmotions label appears in exactly one family."""
    seen: list[str] = [label for labels in mapping.values() for label in labels]
    unknown = sorted(set(seen) - set(GOEMOTIONS_LABELS))
    if unknown:
        raise ValueError(f"mapping uses unknown labels: {unknown}")
    dupes = sorted({label for label in seen if seen.count(label) > 1})
    if dupes:
        raise ValueError(f"labels mapped to more than one family: {dupes}")
    missing = sorted(set(GOEMOTIONS_LABELS) - set(seen))
    if missing:
        raise ValueError(f"labels not mapped to any family: {missing}")


def _check_scores(scores: np.ndarray) -> np.ndarray:
    s = check_matrix(scores, "scores", min_rows=1, n_cols=N_GOEMOTIONS_LABELS)
    return s


def top1_labels(scores: np.ndarray) -> list[str]:
    """Top-1 GoEmotions label per sentence (argmax; ties go to the earlier label).

    Args:
        scores: (n_sentences, 28) scores in GOEMOTIONS_LABELS order. Logits, sigmoid
            probabilities and softmax probabilities give the same argmax.
    """
    s = _check_scores(scores)
    return [GOEMOTIONS_LABELS[j] for j in np.argmax(s, axis=1)]


def _label_weights(scores: np.ndarray, method: Method) -> np.ndarray:
    """Per-sentence weight on each label: one-hot at the top-1 label, or normalized scores."""
    s = _check_scores(scores)
    if method == "top1":
        weights = np.zeros_like(s)
        weights[np.arange(s.shape[0]), np.argmax(s, axis=1)] = 1.0
        return weights
    if method == "soft":
        if np.any(s < 0):
            raise ValueError("soft method needs nonnegative probabilities, not logits")
        totals = s.sum(axis=1, keepdims=True)
        if np.any(totals == 0):
            raise ValueError("soft method: a sentence has all-zero probabilities")
        return s / totals
    raise ValueError(f"unknown method {method!r}; use 'top1' or 'soft'")


def label_set_share(scores: np.ndarray, labels: Sequence[str] | frozenset[str], method: Method = "top1") -> float:
    """Share of sentences whose top-1 label is in `labels` (or soft mass on `labels`)."""
    unknown = sorted(set(labels) - set(GOEMOTIONS_LABELS))
    if unknown:
        raise ValueError(f"unknown labels: {unknown}")
    weights = _label_weights(scores, method)
    cols = [GOEMOTIONS_LABELS.index(label) for label in labels]
    return float(weights[:, cols].sum(axis=1).mean())


def family_prevalence(
    scores: np.ndarray,
    mapping: Mapping[str, Sequence[str]] = MAIN_FAMILIES,
    method: Method = "top1",
) -> dict[str, float]:
    """Prev_k(c) for every family k: the share of sentences in each family.

    Args:
        scores: (n_sentences, 28) classifier scores for one continuation.
        mapping: Family -> GoEmotions labels; MAIN_FAMILIES (Table 9) or
            ROBUSTNESS_FAMILIES (Table 10).
        method: "top1" (paper's main metric) or "soft" (Appendix E.1 rescoring; needs
            probabilities, which are normalized to sum to 1 per sentence).

    Returns:
        Family -> share in [0, 1]; the shares sum to 1. Multiply by 100 for the paper's %.
    """
    _check_mapping(mapping)
    return {family: label_set_share(scores, labels, method) for family, labels in mapping.items()}


def affective_charge(scores: np.ndarray, definition: str = "main", method: Method = "top1") -> float:
    """AffectiveCharge(c): share of sentences in the charged label set.

    Args:
        scores: (n_sentences, 28) classifier scores for one continuation.
        definition: "main" (surprise-curiosity + conflict, Appendix D/G), "threat_inclusive"
            or "expanded" (Appendix E, Table 12).
        method: "top1" or "soft".
    """
    if definition not in CHARGE_DEFINITIONS:
        raise ValueError(f"unknown charge definition {definition!r}; use one of {sorted(CHARGE_DEFINITIONS)}")
    return label_set_share(scores, CHARGE_DEFINITIONS[definition], method)


@dataclass(frozen=True)
class AffectResult:
    """Affect profile of one continuation.

    Attributes:
        n_sentences: Number of sentences N_c.
        top1: Top-1 GoEmotions label of each sentence, in order.
        prevalence: Main-text family shares (Table 9), summing to 1.
        prevalence_robustness: Table 10 family shares, summing to 1.
        charge: AffectiveCharge under each definition in CHARGE_DEFINITIONS.
        method: "top1" or "soft".
    """

    n_sentences: int
    top1: list[str]
    prevalence: dict[str, float]
    prevalence_robustness: dict[str, float]
    charge: dict[str, float]
    method: str


def affect_profile_from_scores(scores: np.ndarray, method: Method = "top1") -> AffectResult:
    """All affect measures from a precomputed (n_sentences, 28) score matrix."""
    s = _check_scores(scores)
    return AffectResult(
        n_sentences=s.shape[0],
        top1=top1_labels(s),
        prevalence=family_prevalence(s, MAIN_FAMILIES, method),
        prevalence_robustness=family_prevalence(s, ROBUSTNESS_FAMILIES, method),
        charge={name: affective_charge(s, name, method) for name in CHARGE_DEFINITIONS},
        method=method,
    )


def affect_profile(sentences: Sequence[str], score_fn: ScoreFn, method: Method = "top1") -> AffectResult:
    """Affect profile of one continuation.

    Args:
        sentences: The continuation's sentences.
        score_fn: Maps sentences to (n, 28) scores in GOEMOTIONS_LABELS order (see
            `make_hf_goemotions_scorer`).
        method: "top1" (main) or "soft" (Appendix E.1).
    """
    sents = check_sentences(sentences)
    scores = _check_scores(score_fn(sents))
    if scores.shape[0] != len(sents):
        raise ValueError(f"score_fn returned {scores.shape[0]} rows for {len(sents)} sentences")
    return affect_profile_from_scores(scores, method)


def make_hf_goemotions_scorer(
    model_id: str = SUBSTITUTE_CLASSIFIER_ID,
    revision: str = SUBSTITUTE_CLASSIFIER_REVISION,
    device: str = "cpu",
    batch_size: int = DEFAULT_CLASSIFIER_BATCH_SIZE,
) -> ScoreFn:
    """Load a GoEmotions sequence classifier and return a scoring function.

    The default model is a SUBSTITUTION for the paper's unreleased literary-adapted model.
    Scores are sigmoid probabilities (the model is multi-label), with columns reordered to
    GOEMOTIONS_LABELS. A sentence longer than the model's maximum input raises an error
    instead of being truncated.

    Args:
        model_id: HuggingFace model id.
        revision: Exact commit hash to load.
        device: Torch device string.
        batch_size: Sentences per forward pass.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    # The checkpoint is stored in float32; request it explicitly so the dtype never depends
    # on library defaults.
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    model.to(device)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    if sorted(id2label.values()) != sorted(GOEMOTIONS_LABELS):
        raise ValueError(f"{model_id} labels do not match the 28 GoEmotions labels: {sorted(id2label.values())}")
    column_order = [next(i for i, name in id2label.items() if name == label) for label in GOEMOTIONS_LABELS]
    max_len = tokenizer.model_max_length

    def score(sentences: Sequence[str]) -> np.ndarray:
        sents = check_sentences(sentences)
        out: list[np.ndarray] = []
        for start in range(0, len(sents), batch_size):
            batch = sents[start : start + batch_size]
            lengths = [len(ids) for ids in tokenizer(batch)["input_ids"]]
            too_long = [i + start for i, n in enumerate(lengths) if n > max_len]
            if too_long:
                raise ValueError(f"sentences {too_long} exceed {max_len} tokens; refusing to truncate")
            enc = tokenizer(batch, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**enc).logits
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
            out.append(probs[:, column_order])
        return np.vstack(out)

    return score
