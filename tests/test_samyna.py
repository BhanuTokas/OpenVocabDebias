"""SaMyNa baseline: epoch choice, sample selection, keywords and their scores."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from clip_debias import samyna


def test_margin_is_zero_when_correct():
    probs = np.array([[0.9, 0.1], [0.3, 0.7], [0.4, 0.6]])
    d = samyna.misclassification_margin(probs, np.array([0, 0, 1]))
    np.testing.assert_allclose(d, [0.0, 0.4, 0.0])


def test_select_epoch_averages_over_the_errors_only():
    # epoch 0: many small errors; epoch 1: one confident error (Eq. 2)
    t, means = samyna.select_epoch(
        [np.array([0.1, 0.1, 0.1, 0.0]), np.array([0.0, 0.0, 0.0, 0.5]), np.zeros(4)]
    )
    assert t == 1 and means == pytest.approx([0.1, 0.5, 0.0])


def test_k_medoids_one_per_cluster_and_members():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [10, 0], [0, 10]])
    x = np.concatenate([c + 0.1 * rng.standard_normal((30, 2)) for c in centres])
    med = samyna.k_medoids(x, 3, seed=0)
    assert sorted(set((med // 30).tolist())) == [0, 1, 2]  # an actual point of each
    assert len(samyna.k_medoids(x[:2], 3)) == 2  # fewer points than k: all
    sub = samyna.k_medoids(x, 3, seed=0, max_points=20)  # subsampled path
    assert len(set(sub.tolist())) == 3 and sub.max() < len(x)


def test_k_medoids_large_input_in_little_memory():
    """4000 points of 512 features (the CelebA cap): the broadcast distance
    computation needed ~65 GB; the Gram form needs the 4000 x 4000 matrix."""
    import tracemalloc

    x = np.random.default_rng(0).standard_normal((6000, 512)).astype(np.float32)
    tracemalloc.start()
    med = samyna.k_medoids(x, 10, seed=0, max_points=4000, n_iter=2)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(set(med.tolist())) == 10 and med.max() < len(x)
    assert peak < 2e9  # bytes


def test_select_samples_misclassified_as_the_class_by_margin():
    feats = np.arange(10, dtype=float)[:, None]
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    pred = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1])
    margin = np.array([0, 0, 0, 0.2, 0, 0, 0.1, 0.9, 0.5, 0])
    out = samyna.select_samples(feats, y, pred, margin, k=2)
    med0, wrong0 = out[0]
    assert set(med0) <= {0, 1, 2}  # class 0, predicted 0
    assert wrong0.tolist() == [7, 8]  # predicted 0 but class 1, most confident first
    assert out[1][1].tolist() == [3]  # the only sample predicted 1 of class 0


def test_keyword_pool_frequency_filter():
    caps = {
        0: ["A bird in the forest.", "a bird near trees", "forest, again"],
        1: ["a duck on water", "water and sky", "a gull"],
    }
    pool = samyna.keyword_pool(
        caps, str.split, {"a", "in", "the", "and", "on", "near"}, 0.5
    )
    # "forest" appears as "forest." / "forest," with str.split: punctuation is
    # kept by this tokenizer, so only exact tokens count
    assert "bird" in pool and "water" in pool
    assert "sky" not in pool and "gull" not in pool  # 1 of 3 < 0.5


def test_caption_words_drop_stop_words_and_punctuation():
    words = samyna.caption_words(
        "The bird, 2 ducks.",
        lambda s: s.replace(",", " ,").replace(".", " .").split(),
        {"the"},
    )
    assert words == {"bird", "ducks"}


def test_class_embedding_is_eq3_double_sum():
    g = torch.Generator().manual_seed(0)
    c, m = torch.randn(4, 5, generator=g), torch.randn(3, 5, generator=g)
    eq3 = sum(c[i] + m[j] for i in range(4) for j in range(3)) / (2 * 4 * 3)
    torch.testing.assert_close(samyna.class_embedding(c, m), eq3)
    torch.testing.assert_close(samyna.class_embedding(c, m[:0]), c.mean(0))


def test_center_and_score_keywords():
    e = {0: torch.tensor([1.0, 0.0]), 1: torch.tensor([0.0, 1.0])}
    star = samyna.center_classes(e)
    torch.testing.assert_close(star[0] + star[1], torch.zeros(2))  # Eq. 4
    words = ["forest", "ocean", "bird"]
    emb = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]])
    found = samyna.score_keywords(words, emb, star, t_sim=0.2)
    assert [w for w, _ in found[0]] == ["forest"]  # "bird" is shared: cos 0
    assert [w for w, _ in found[1]] == ["ocean"]
    assert found[0][0][1] == pytest.approx(1.0)


def test_paper_keywords_are_per_class():
    for dataset in ("waterbirds", "celeba"):
        kw = samyna.PAPER_KEYWORDS[dataset]
        assert set(kw) == {0, 1} and all(kw.values())
    assert samyna.PAPER_KEYWORDS["waterbirds"][0][0] == "forest"
    assert "woman" in samyna.PAPER_KEYWORDS["celeba"][1]
