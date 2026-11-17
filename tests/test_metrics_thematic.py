"""Tests for swf.metrics.thematic with hand-computed values."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from swf.metrics.thematic import (
    coefficient_of_variation,
    jump_sizes,
    make_openai_embedder,
    shuffle_null,
    thematic_cv_from_embeddings,
    thematic_motion,
)

# Points on a line: jumps 1, 2, 3 (without normalization).
LINE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0], [1.0, 5.0]])


def unit(deg: float) -> list[float]:
    rad = math.radians(deg)
    return [math.cos(rad), math.sin(rad)]


def test_jump_sizes_l2_unnormalized():
    np.testing.assert_allclose(jump_sizes(LINE, "l2", normalize=False), [1.0, 2.0, 3.0])


def test_cv_sample_and_population_sd():
    # jumps 1,2,3: mean 2; sample sd 1 -> 0.5; population sd sqrt(2/3) -> 0.408248
    res = thematic_cv_from_embeddings(LINE, "l2", ddof=1, normalize=False)
    assert res.cv == pytest.approx(0.5)
    assert res.mean_jump == pytest.approx(2.0)
    assert res.sd_jump == pytest.approx(1.0)
    assert res.n_sentences == 4
    pop = thematic_cv_from_embeddings(LINE, "l2", ddof=0, normalize=False)
    assert pop.cv == pytest.approx(math.sqrt(2 / 3) / 2)


def test_normalized_l2_equal_jumps_give_zero_cv():
    # Unit vectors at 0, 90, 180 degrees: both jumps sqrt(2).
    emb = np.array([unit(0), unit(90), unit(180)])
    np.testing.assert_allclose(jump_sizes(emb), [math.sqrt(2)] * 2)
    assert thematic_cv_from_embeddings(emb).cv == pytest.approx(0.0, abs=1e-12)


def test_normalization_changes_l2_but_not_cosine():
    emb = np.array([unit(0), unit(60), unit(180)]) * np.array([[1.0], [5.0], [2.0]])
    # cosine distances: 1 - cos60 = 0.5, 1 - cos120 = 1.5 -> mean 1, sample sd sqrt(0.5)
    cos = thematic_cv_from_embeddings(emb, "cosine", normalize=False)
    assert cos.cv == pytest.approx(math.sqrt(0.5))
    assert thematic_cv_from_embeddings(emb, "cosine", normalize=True).cv == pytest.approx(cos.cv)
    raw = thematic_cv_from_embeddings(emb, "l2", normalize=False).cv
    normed = thematic_cv_from_embeddings(emb, "l2", normalize=True).cv
    assert raw != pytest.approx(normed)


def test_coefficient_of_variation_errors():
    with pytest.raises(ValueError):
        coefficient_of_variation(np.array([1.0]))
    with pytest.raises(ValueError):
        coefficient_of_variation(np.array([0.0, 0.0]))


def test_too_few_sentences_and_bad_input():
    with pytest.raises(ValueError):
        thematic_cv_from_embeddings(LINE[:2], normalize=False)
    with pytest.raises(ValueError):
        thematic_cv_from_embeddings(np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]))  # zero vector
    with pytest.raises(ValueError):
        thematic_cv_from_embeddings(np.array([[1.0, np.nan], [0.0, 1.0], [1.0, 1.0]]))
    with pytest.raises(ValueError):
        jump_sizes(LINE, "manhattan")


def fake_embed(sentences):
    """Deterministic fake embedder: maps each sentence to a fixed vector by its length."""
    return np.array([[len(s), 1.0, (len(s) % 3) + 1.0] for s in sentences])


def test_thematic_motion_uses_embed_fn_and_validates():
    sents = ["One.", "Two words.", "Three words here.", "Four."]
    direct = thematic_cv_from_embeddings(fake_embed(sents))
    assert thematic_motion(sents, fake_embed).cv == pytest.approx(direct.cv)
    with pytest.raises(TypeError):
        thematic_motion("A single string.", fake_embed)
    with pytest.raises(ValueError):
        thematic_motion(["a", "", "c"], fake_embed)
    with pytest.raises(ValueError):
        thematic_motion(sents, lambda s: fake_embed(s)[:-1])


def test_shuffle_null_exhaustive_three_sentences():
    # Points 0, 1, 3 on a line. Over all 6 orders the CVs are
    # 2x CV(1,2)=0.4714, 2x CV(3,2)=0.2828, 2x CV(1,3)=0.7071 -> mean 0.48713.
    emb = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    expected_null = (2 * (math.sqrt(0.5) / 1.5) + 2 * (math.sqrt(0.5) / 2.5) + 2 * (math.sqrt(2) / 2)) / 6
    res = shuffle_null(emb, seed=0, n_permutations=20000, normalize=False)
    assert res.observed_cv == pytest.approx(math.sqrt(0.5) / 1.5)
    assert res.null_cv == pytest.approx(expected_null, abs=0.005)
    assert res.excess == pytest.approx(res.observed_cv - res.null_cv)
    assert res.permuted_cvs.shape == (20000,)


def test_shuffle_null_reproducible_and_default_count():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(12, 8))
    a = shuffle_null(emb, seed=7)
    b = shuffle_null(emb, seed=7)
    assert a.permuted_cvs.shape == (200,)
    np.testing.assert_array_equal(a.permuted_cvs, b.permuted_cvs)
    med = shuffle_null(emb, seed=7, null_statistic="median")
    assert med.null_cv == pytest.approx(float(np.median(a.permuted_cvs)))
    with pytest.raises(ValueError):
        shuffle_null(emb, seed=7, n_permutations=0)


class FakeEmbeddings:
    """Mimics client.embeddings.create; returns items in reverse order to test sorting."""

    def __init__(self, dim: int):
        self.dim = dim
        self.calls: list[dict] = []

    def create(self, model, input, dimensions):  # noqa: A002 - mirrors the OpenAI signature
        self.calls.append({"model": model, "input": list(input), "dimensions": dimensions})
        data = [SimpleNamespace(index=i, embedding=[float(len(s))] * self.dim) for i, s in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)))


def test_openai_embedder_batches_and_orders():
    fake = FakeEmbeddings(dim=4)
    embed = make_openai_embedder(SimpleNamespace(embeddings=fake), model="m", dimensions=4, batch_size=2)
    out = embed(["a", "bb", "ccc"])
    assert out.shape == (3, 4)
    np.testing.assert_array_equal(out[:, 0], [1.0, 2.0, 3.0])
    assert [c["input"] for c in fake.calls] == [["a", "bb"], ["ccc"]]
    assert all(c["dimensions"] == 4 and c["model"] == "m" for c in fake.calls)


def test_openai_embedder_rejects_wrong_size():
    fake = FakeEmbeddings(dim=3)  # returns 3-d vectors although 4 are requested
    embed = make_openai_embedder(SimpleNamespace(embeddings=fake), dimensions=4)
    with pytest.raises(ValueError):
        embed(["x"])
    with pytest.raises(ValueError):
        make_openai_embedder(SimpleNamespace(embeddings=fake), batch_size=0)
