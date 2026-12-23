"""Error directions on synthetic embeddings with a planted bias."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from build_caption_vocab import noun_phrases, pick
from discover_biases import prompt_scores
from clip_debias.discovery import (
    as_prompt,
    check_direction_flags,
    combine_subspaces,
    direction_scores,
    cluster_error_directions,
    direction_codes,
    error_directions,
    load_direction_rows,
    load_direction_file,
    name_by_cosine,
    remove_class_direction,
    target_filter,
    wordnet_target_words,
    load_vocabulary,
    residual_scores,
)


def planted(n=4000, D=32, seed=0):
    """Embeddings with a bias direction b; within each class the model errs on
    the examples whose bias score points the 'wrong' way."""
    g = torch.Generator().manual_seed(seed)
    b = F.normalize(torch.randn(D, generator=g), dim=0)
    y = np.random.default_rng(seed).integers(0, 2, n)
    s = torch.randn(n, generator=g)
    v = torch.randn(n, D, generator=g) * 0.3 + 2 * s[:, None] * b
    err = np.where(y == 0, s.numpy() > 1.0, s.numpy() < -1.0)
    return v, y, err, b


def test_error_directions_recover_the_planted_bias():
    v, y, err, b = planted()
    dirs, classes = error_directions(v, y, err)
    assert classes == [0, 1]
    assert torch.allclose(dirs.norm(dim=1), torch.ones(2))
    assert (dirs @ b).abs().min() > 0.9


def test_error_directions_skip_classes_with_too_few_errors():
    v, y, err, _ = planted()
    err = err & (y == 0)
    _, classes = error_directions(v, y, err)
    assert classes == [0]


def test_residual_scores_remove_the_prompted_concept():
    v, y, err, b = planted()
    dirs, _ = error_directions(v, y, err)
    z = residual_scores(v, b[None], dirs)  # the prompted subspace is b itself
    zb = v @ b
    for j in range(z.shape[1]):
        assert abs(np.corrcoef(z[:, j].numpy(), zb.numpy())[0, 1]) < 0.05
    z0 = residual_scores(v, None, dirs)  # nothing prompted: the bias stays
    assert abs(np.corrcoef(z0[:, 0].numpy(), zb.numpy())[0, 1]) > 0.9


def test_as_prompt():
    assert as_prompt("a forest") == "a forest"
    assert as_prompt("makeup") == "a photo of makeup"


def test_direction_scores_keep_a_bias_shared_by_both_classes():
    v, y, err, b = planted()
    dirs, _ = error_directions(v, y, err)  # both classes point along b
    zb = (v @ b).numpy()
    corr = lambda a: abs(np.corrcoef(a.numpy(), zb)[0, 1])
    assert corr(residual_scores(v, None, dirs)[:, 1]) < 0.5  # a joint fit strips it
    z = direction_scores(v, None, dirs)
    assert corr(z[:, 0]) > 0.9 and corr(z[:, 1]) > 0.9


def test_load_vocabulary_is_a_union_without_repeats(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("water surface\n\nforest canopy\n")
    b.write_text("forest canopy\nsandy beach\n")
    assert load_vocabulary([str(a), str(b)]) == [
        "water surface",
        "forest canopy",
        "sandy beach",
    ]


def test_prompt_scores_do_not_reward_labelling_the_class():
    # concept agrees with the class on 95% of examples, as in Waterbirds
    y = np.array([0] * 95 + [0] * 5 + [1] * 5 + [1] * 95)
    c = np.array([0] * 95 + [1] * 5 + [0] * 5 + [1] * 95)
    s = prompt_scores(y.astype(bool), c.astype(bool).astype(int), y)
    assert s["prompt_acc"] == 0.95
    assert s["prompt_bal"] == 0.5 and s["prompt_worst"] == 0.0
    good = prompt_scores(c.astype(bool), c, y)
    assert good["prompt_bal"] == 1.0 and good["prompt_worst"] == 1.0


def fake_tagger(words):
    nouns = {"bird", "branch", "tree", "water", "lake", "woman", "dress"}
    adjs = {"small", "tall", "blue", "red"}
    return [(w, "NN" if w in nouns else "JJ" if w in adjs else "DT") for w in words]


def test_noun_phrases_from_a_caption():
    got = noun_phrases(
        "A small bird sitting on a tall tree branch near blue water", fake_tagger
    )
    assert {"small bird", "tall tree branch", "blue water"} <= got
    assert {"bird", "tree", "branch", "water"} <= got
    assert not any(p.endswith(("small", "tall", "blue")) for p in got)


def test_pick_takes_errors_and_as_many_correct_per_class():
    y = np.array([0] * 50 + [1] * 50)
    err = np.zeros(100, bool)
    err[:5], err[50:80] = True, True
    out = pick(y, err, per_class=10, rng=np.random.default_rng(0))
    for k, n in ((0, 5), (1, 10)):
        assert sum(1 for _, c, e in out if c == k and e) == n
        assert sum(1 for _, c, e in out if c == k and not e) == n
    assert all(err[i] == e for i, _, e in out)


def test_clusters_split_two_biases_within_a_class():
    g = torch.Generator().manual_seed(0)
    D, n = 32, 3000
    a, b = F.normalize(torch.randn(2, D, generator=g), dim=-1)
    v = torch.randn(n, D, generator=g) * 0.1
    y = np.zeros(n, int)
    err = np.zeros(n, bool)
    err[:150], err[150:300] = True, True
    v[:150] += 2 * a  # errors of one kind
    v[150:300] += 2 * b  # and of another
    dirs, classes, ids, sizes = cluster_error_directions(v, y, err, max_k=3)
    assert classes == [0, 0] and sorted(sizes) == [150, 150]
    cos = (dirs @ torch.stack([a, b]).T).abs()
    assert cos.max(dim=0).values.min() > 0.9
    one, *_ = cluster_error_directions(v, y, err, max_k=1)
    assert len(one) == 1


def test_remove_class_direction_is_orthogonal_to_the_class_difference():
    v, y, err, _ = planted()
    dirs, _ = error_directions(v, y, err)
    out = remove_class_direction(dirs, v, y)
    c = F.normalize(v[y == 1].mean(0) - v[y == 0].mean(0), dim=0)
    assert (out @ c).abs().max() < 1e-5
    assert torch.allclose(out.norm(dim=1), torch.ones(len(out)))


def test_name_by_cosine_keep_mask():
    text = torch.eye(4)
    d = torch.tensor([1.0, 0.5, 0.0, 0.0])
    vocab = ["a", "b", "c", "d"]
    pos, _ = name_by_cosine(vocab, text, d, n=1, center=False)
    assert pos[0][0] == "a"
    pos, _ = name_by_cosine(
        vocab, text, d, n=1, center=False, keep=np.array([0, 1, 1, 1])
    )
    assert pos[0][0] == "b"


def test_name_by_cosine_ranks_by_text_similarity():
    text = torch.eye(3)
    pos, neg = name_by_cosine(
        ["a", "b", "c"], text, torch.tensor([0.0, 1, 0]), n=1, center=False
    )
    assert pos[0][0] == "b" and neg[0][0] in {"a", "c"}


def test_load_direction_file_is_orthonormal(tmp_path):
    d = F.normalize(
        torch.randn(3, 16, generator=torch.Generator().manual_seed(0)), dim=-1
    )
    f = tmp_path / "x_dirs.npz"
    np.savez(f, dirs=d.numpy(), classes=np.array([0, 1, 1]))
    q = load_direction_file(str(f))
    assert torch.allclose(q @ q.T, torch.eye(3), atol=1e-5)
    one = load_direction_file(str(f), rows=[1])
    assert one.shape == (1, 16) and abs(float(one[0] @ d[1])) > 0.999


def test_target_filter_drops_class_words_and_class_phrases():
    # the place b agrees with the class a on 90% of examples; three phrases:
    # one reading b (a background), one reading a (a species), one named "bird"
    g = torch.Generator().manual_seed(0)
    D, n = 16, 4000
    a, b = torch.eye(D)[0], torch.eye(D)[1]
    y = np.random.default_rng(0).integers(0, 2, n)
    place = np.where(np.random.default_rng(1).random(n) < 0.9, y, 1 - y)
    v = torch.randn(n, D, generator=g) * 0.3
    v += torch.as_tensor(2.0 * y - 1)[:, None].float() * a
    v += torch.as_tensor(2.0 * place - 1)[:, None].float() * b
    z = v @ b + 0.3 * torch.randn(n, generator=g)  # the direction reads the place
    # plus neutral phrases, so that centring the vocabulary changes little
    vocab = ["ocean", "pelican", "sea bird"] + [f"other {i}" for i in range(8)]
    text = torch.cat([torch.stack([b, a, b]), torch.eye(D)[4:12]])
    keep, dropped = target_filter(vocab, text, v, z, y, ["bird"])
    assert keep[:3].tolist() == [True, False, False]
    assert {d["phrase"]: d["reason"] for d in dropped}["sea bird"].startswith("names")
    keep2, _ = target_filter(vocab, text, v, z, y, [], partial=False)
    assert keep2.all()


def test_direction_codes_split_on_the_planted_bias(tmp_path):
    v, y, err, b = planted()
    dirs, _ = error_directions(v, y, err)
    f = tmp_path / "x_dirs.npz"
    np.savez(f, dirs=dirs.numpy(), classes=np.array([0, 1]))
    d = load_direction_rows(str(f), rows=[0])
    assert d.shape == (1, v.shape[1])
    code = direction_codes(d, v, [float((v @ d[0]).median())], shift=1)
    assert set(code.unique().tolist()) == {0, 2}
    side = (v @ b > 0).long()
    agree = (((code >> 1) & 1) == side).float().mean()
    assert max(agree, 1 - agree) > 0.9


def test_wordnet_target_words_finds_kinds_and_parts_of_the_class():
    import pytest

    nltk = pytest.importorskip("nltk")
    try:
        from nltk.corpus import wordnet as wn

        wn.synsets("bird")
    except LookupError:
        if not nltk.download("wordnet", quiet=True):
            pytest.skip("WordNet not available")
        from nltk.corpus import wordnet as wn
    vocab = ["white pelican", "duck swimming", "long beak", "forest", "ocean", "boat"]
    found = wordnet_target_words(vocab, ["bird"], wn=wn)
    assert {"pelican", "duck", "beak"} <= set(found)
    assert not {"forest", "ocean", "boat"} & set(found)


def test_combine_subspaces_dirs_and_decor():
    p = torch.eye(6)[:2]  # prompt subspace: e0, e1
    d = F.normalize(torch.tensor([[1.0, 0, 1, 0, 0, 0]]), dim=-1)  # adds e2
    s = combine_subspaces(p, d)
    assert s.shape == (3, 6)
    assert torch.allclose(s @ s.T, torch.eye(3), atol=1e-5)  # orthonormal
    assert (
        torch.linalg.matrix_rank(torch.cat([s, torch.eye(6)[:3]])) == 3
    )  # spans e0..e2
    dd = torch.eye(6)[5:6]
    assert torch.equal(combine_subspaces(p, d, dd, "replace"), dd)
    assert combine_subspaces(p, d, dd, "add").shape == (4, 6)
    assert combine_subspaces(None, d).shape == (1, 6)  # directions only
    with pytest.raises(ValueError):
        combine_subspaces(None, None, dd)  # no concept at all


def test_check_direction_flags():
    from types import SimpleNamespace

    base = dict(
        eraser="none",
        align="proj",
        repulse="orth",
        group_reweight="none",
        zs_cutoff="zero",
        group_dro="none",
        decor_dirs=None,
        decor_mode="replace",
    )
    check_direction_flags(
        SimpleNamespace(**base, dir_concepts=None)
    )  # nothing to check
    with pytest.raises(SystemExit):  # no train CLIP pass for the cutoffs
        check_direction_flags(SimpleNamespace(**base, dir_concepts="d.npz"))
    ok = {**base, "group_reweight": "pseudo"}
    check_direction_flags(SimpleNamespace(**ok, dir_concepts="d.npz"))
    with pytest.raises(SystemExit):  # replace would drop the direction concepts
        check_direction_flags(
            SimpleNamespace(**{**ok, "decor_dirs": "x.npz"}, dir_concepts="d.npz")
        )
    check_direction_flags(
        SimpleNamespace(
            **{**ok, "decor_dirs": "x.npz", "decor_mode": "add"}, dir_concepts="d.npz"
        )
    )


def test_remove_class_direction_needs_binary_labels():
    v = torch.randn(10, 4)
    with pytest.raises(ValueError):
        remove_class_direction(
            F.normalize(torch.randn(1, 4), dim=-1), v, np.zeros(10, int)
        )


EMBED_DIMS = {
    "resnet18": 512,
    "resnet50": 2048,
    "vit_b_16": 768,
    "swin_t": 768,
    "convnext_tiny": 768,
    "efficientnet_b0": 1280,
    "dinov2_vitb14": 768,
    "clip_vit_b16": 768,
}


def test_every_backbone_has_an_expected_dim():
    from clip_debias.models import BACKBONES

    assert set(BACKBONES) == set(EMBED_DIMS)


@pytest.mark.parametrize("name", list(EMBED_DIMS))
def test_backbone_head_and_embed(name):
    """For every backbone (random init, offline): the head is a fresh
    nn.Linear(embed_dim, 2), embed is (B, embed_dim), and the logits are the
    head applied to embed (last_layer.py retrains the head on embed)."""
    from types import SimpleNamespace

    import torch

    from clip_debias.models import DebiasedClassifier

    torch.manual_seed(0)
    dim = EMBED_DIMS[name]
    cfg = SimpleNamespace(pretrained=False, proj_hidden_dim=32, proj_out_dim=16)
    m = DebiasedClassifier(name, 2, cfg).eval()
    assert m.head.in_features == dim and m.head.out_features == 2
    # Without a bias the logits are E(x) Wᵀ alone; compared relative to their
    # scale, since some random-init backbones give tiny features (EfficientNet
    # ~1e-14), where an absolute tolerance would pass anything.
    with torch.no_grad():
        m.head.bias.zero_()
        out = m(torch.randn(2, 3, 224, 224))
    e, logits = out["embed"], out["logits"]
    assert logits.shape == (2, 2) and e.shape == (2, dim)
    assert out["proj"].shape == (2, 16)
    scale = logits.abs().max().item()
    assert scale > 0
    torch.testing.assert_close(
        logits, e @ m.head.weight.T, rtol=1e-4, atol=1e-5 * scale
    )
    # the two samples get different features (the hook does not read a constant)
    assert (e[0] - e[1]).abs().max() > 1e-3 * e.abs().max()
