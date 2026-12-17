"""Bias-to-Text baseline: keyword scoring, grouping and prompts."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from clip_debias.b2t import (
    PAPER_GROUPS,
    TEMPLATES,
    clip_scores,
    extract_keywords,
    group_prompts,
    specific_keywords,
)
from clip_debias.clip_oracle import zeroshot_concept_codes


def test_templates_match_official_count():
    assert len(TEMPLATES) == len(set(TEMPLATES)) == 80
    assert all(t.count("{}") == 1 for t in TEMPLATES)
    for t in ("a photo of a {}.", "itap of my {}.", "the {} in a video game."):
        assert t in TEMPLATES


def test_clip_scores_sign():
    text = torch.eye(3)
    v = F.normalize(torch.tensor([[1.0, 0.1, 0], [1, 0, 0.1], [0.1, 1, 0]]), dim=-1)
    s = clip_scores(v, torch.tensor([True, True, False]), text)
    assert s[0] > 0 > s[1]  # keyword 0 is in the errors, keyword 1 in the correct


def test_specific_keywords_drop_negative_and_shared():
    found = specific_keywords(
        {
            0: {"ocean": 2.0, "bird": 1.0, "grass": -0.5, "boat": 3.0},
            1: {"forest": 1.0, "bird": 0.2, "ocean": -1.0},
        }
    )
    # "bird" is positive in both; "ocean" is negative for class 1, so it stays
    assert found == {0: ["boat", "ocean"], 1: ["forest"]}


def test_group_prompts():
    assert len(group_prompts(["forest", "tree"], ["{}", "bird on {}"])) == 80 * 4
    assert "a photo of a bird on forest." in group_prompts(["forest"], ["bird on {}"])
    assert "a photo of a ." in group_prompts([])  # official CelebA empty group
    for pos, neg, templates in PAPER_GROUPS.values():
        assert group_prompts(pos, templates) and group_prompts(neg, templates)


def test_zeroshot_normalize_is_the_official_rule():
    """Each side's mean re-normalised: a diffuse group is not penalised for its
    shorter mean."""
    emb = {
        "a": torch.tensor([1.0, 0.0, 0.0]),
        "b": torch.tensor([0.0, 1.0, 0.0]),
        "c": torch.tensor([0.0, 0.0, 1.0]),
    }
    oracle = SimpleNamespace(encode_text=lambda p: torch.stack([emb[x] for x in p]))
    v = F.normalize(torch.tensor([[0.6, 0.6, 0.65]]), dim=-1)
    pairs = [(["a", "b"], ["c"])]
    assert zeroshot_concept_codes(oracle, pairs, v).tolist() == [0]
    assert zeroshot_concept_codes(oracle, pairs, v, normalize=True).tolist() == [1]


def test_extract_keywords_one_sentence_per_caption():
    pytest.importorskip("yake")
    caps = ["a bird on the water", "a bird in the forest", "a duck on the water"] * 5
    kw = extract_keywords(caps)
    assert "water" in kw and "bird" in kw
    assert not any("water a" in k for k in kw)  # nothing across two captions
    assert extract_keywords([]) == []
