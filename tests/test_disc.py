"""DISC baseline: concept bank, CAVs, counterfactuals, relevance, sensitivity."""

import os

import numpy as np
import pytest
import torch

from clip_debias import disc


def test_bank_categories():
    wb = disc.bank_concepts(disc.DATASET_CATEGORIES["waterbirds"])
    assert len(wb) == len(set(wb))
    assert {"forest", "bamboo", "water", "greenness", "stripes"} <= set(wb)
    assert "bird" not in wb  # "others" is not a Waterbirds category in DISC
    every = disc.bank_concepts(disc.DATASET_CATEGORIES["celeba"])
    assert {"hair", "female_face", "forest"} <= set(every)
    # duplicates across categories (e.g. "ground") counted once
    assert every.count("ground") == 1


def test_concept_dirs_one_level_down(tmp_path):
    for sub, name in (("texture", "stripes"), ("non_texture", "forest")):
        os.makedirs(tmp_path / sub / name / "positives")
    os.makedirs(tmp_path / "bamboo" / "positives")
    found = disc.concept_dirs(str(tmp_path), ["stripes", "forest", "bamboo", "lake"])
    assert set(found) == {"stripes", "forest", "bamboo"}


def test_concept_images_skip_truncated(tmp_path):
    from PIL import Image

    for i in range(4):
        Image.new("RGB", (32, 32), (i * 40, 0, 0)).save(tmp_path / f"{i:03d}.png")
    data = (tmp_path / "001.png").read_bytes()
    (tmp_path / "001.png").write_bytes(data[: len(data) // 2])  # truncated
    good, bad = disc.concept_images(str(tmp_path), 3)
    assert [os.path.basename(p) for p in good] == ["000.png", "002.png", "003.png"]
    assert [os.path.basename(p) for p in bad] == ["001.png"]


def _bank(seed=0, d=4, n=3, per=50):
    rng = np.random.default_rng(seed)
    feats = {
        f"c{i}": rng.standard_normal((per, d)) + 4 * np.eye(d)[i] for i in range(n)
    }
    return disc.learn_cavs(feats, c_svm=0.1, seed=seed)


def test_learn_cavs_separates_concepts():
    bank, acc = _bank()
    assert min(acc.values()) > 0.9
    assert (bank.pos_mean > 0).all() and (bank.neg_mean < 0).all()
    assert (bank.max_margin > bank.min_margin).all()
    # concept i's normal points along axis i
    assert (bank.W.argmax(1) == torch.arange(3)).all()


def test_counterfactual_flips_through_the_right_concept():
    bank, _ = _bank()
    # head: class 1 iff feature 0 is large, i.e. concept c0 present
    hw, hb = torch.tensor([[-1.0, 0, 0, 0], [1.0, 0, 0, 0]]), torch.tensor([0.0, -2.0])
    emb = torch.zeros(5, 4)  # class 0 under the head
    W, ok = disc.counterfactual(emb, torch.ones(5, dtype=torch.long), bank, hw, hb)
    assert ok.all()
    assert (W[:, 0] > W[:, 1:].abs().max(1).values).all()  # mostly concept c0
    # never beyond the train margin range of a concept
    new_margin = bank.margins(emb + W @ bank.normalized())
    assert (new_margin <= bank.max_margin + 1e-4).all()


def test_topk_mass():
    p = torch.tensor([0.3, 0.25, 0.2, 0.15, 0.1])
    assert disc.topk_mass(p) == 1  # cumulative 0.55 passes 0.5 at index 1
    assert disc.topk_mass(torch.tensor([0.6, 0.4])) == 1  # official: 0; one kept
    assert disc.topk_mass(torch.full((100,), 0.01)) == 20  # cap


def test_relevant_concepts_ties_concept_to_class():
    bank, _ = _bank()
    hw, hb = torch.tensor([[-1.0, 0, 0, 0], [1.0, 0, 0, 0]]), torch.tensor([0.0, -2.0])
    rng = np.random.default_rng(1)
    emb = torch.from_numpy(rng.standard_normal((40, 4)) * 0.3).float()
    emb[20:, 0] += 4.0  # class 1 images carry concept c0
    y = torch.tensor([0] * 20 + [1] * 20)
    rel = disc.relevant_concepts(emb, y, bank, hw, hb)
    assert rel[1][0][0] == "c0"  # moving to class 1 adds c0
    for names, prob in rel.values():  # the kept head of a normalised distribution
        assert len(names) == len(prob) >= 1 and float(prob.sum()) <= 1 + 1e-6
        assert (prob[:-1] >= prob[1:]).all()


def test_environments_join_one_cluster_per_class():
    y = np.array([0, 0, 0, 1, 1, 1])
    cluster = np.array([0, 1, 2, 0, 1, 2])
    envs = disc.environments(
        y, cluster, {0: np.array([2, 0, 1]), 1: np.array([0, 1, 2])}
    )
    assert [e.tolist() for e in envs] == [[2, 3], [0, 4], [1, 5]]


def test_concept_tendency_and_sensitivity():
    bank, _ = _bank()
    hw, hb = torch.randn(2, 4), torch.zeros(2)
    emb, y = torch.randn(8, 4), torch.tensor([0, 1] * 4)
    p = disc.concept_tendency(bank, emb, y, hw, hb, lr=1e-3)
    assert p.shape == (3, 2) and torch.allclose(p.sum(1), torch.ones(3))
    probs = [p, disc.concept_tendency(bank, emb[:4] * 3, y[:4], hw, hb, lr=1.0)]
    s = disc.class_sensitivity(probs, 1, [0, 2])
    assert s.shape == (2,) and abs(float(s.sum()) - 1) < 1e-6
    flat = disc.class_sensitivity([p, p], 1, [0, 1, 2])  # no variation: uniform
    assert torch.allclose(flat, torch.full((3,), 1 / 3))


def test_cluster_classes_per_class():
    pytest.importorskip("umap")
    rng = np.random.default_rng(0)
    emb = np.concatenate([rng.standard_normal((60, 5)) + 6 * (i % 3) for i in range(6)])
    y = np.repeat([0, 1], 180)
    cl = disc.cluster_classes(emb, y, np.ones(len(y), bool), n_clusters=3)
    assert set(cl.tolist()) == {0, 1, 2}
