"""
b2t.py — Bias-to-Text (B2T, Kim et al., CVPR 2024) as a bias-discovery baseline.

Follows the official code (github.com/alinlab/b2t):
  1. YAKE keywords from the captions of each class's misclassified images
     (top 20, up to 3 words, dedup 0.9);
  2. CLIP score of a keyword = mean similarity (x100) of "a photo of a <keyword>"
     to the class's misclassified images minus to its correct images;
  3. a keyword is class-specific bias if its score is positive and it is not also
     a positive keyword of the other class;
  4. bias pseudo-labels by CLIP zero-shot between two keyword groups, each the
     mean of 80 templates x class templates x keywords; GroupDRO on them.

The official step from 3 to 4 is manual: the authors chose which keywords form
the two groups (PAPER_GROUPS).  `group_prompts` also accepts the keywords as
found, so the method can be run without that choice.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

_A_THE = [
    "a photo of {} {{}}.",
    "a photo of {} cool {{}}.",
    "a photo of {} small {{}}.",
    "a photo of {} large {{}}.",
    "a photo of {} nice {{}}.",
    "a photo of {} weird {{}}.",
    "a photo of {} clean {{}}.",
    "a photo of {} dirty {{}}.",
    "a photo of {} hard to see {{}}.",
    "a bad photo of {} {{}}.",
    "a black and white photo of {} {{}}.",
    "a blurry photo of {} {{}}.",
    "a bright photo of {} {{}}.",
    "a dark photo of {} {{}}.",
    "a close-up photo of {} {{}}.",
    "a cropped photo of {} {{}}.",
    "a low resolution photo of {} {{}}.",
    "a jpeg corrupted photo of {} {{}}.",
    "a good photo of {} {{}}.",
    "a pixelated photo of {} {{}}.",
    "a drawing of {} {{}}.",
    "a tattoo of {} {{}}.",
    "a painting of {} {{}}.",
    "a sculpture of {} {{}}.",
    "a rendition of {} {{}}.",
    "a rendering of {} {{}}.",
    "a sketch of {} {{}}.",
    "a doodle of {} {{}}.",
    "art of {} {{}}.",
    "graffiti of {} {{}}.",
    "itap of {} {{}}.",
    "{} {{}} in a video game.",
    "{} embroidered {{}}.",
    "{} origami {{}}.",
    "{} cartoon {{}}.",
    "{} toy {{}}.",
    "{} plastic {{}}.",
    "{} plushie {{}}.",
]
# The official list (CLIP's ImageNet templates), as a set; order has no effect on
# the mean embedding.
TEMPLATES = [t.format(a) for t in _A_THE for a in ("a", "the")] + [
    "a photo of one {}.",
    "a photo of my {}.",
    "a photo of many {}.",
    "itap of my {}.",
]

# b2t_debias/{waterbirds,celeba}_templates.py: the keyword groups the authors
# picked by hand from B2T's output, and their class templates.
PAPER_GROUPS: Dict[str, Tuple[List[str], List[str], List[str]]] = {
    "waterbirds": (
        ["forest", "woods", "tree", "branch"],
        ["ocean", "beach", "surfer", "boat", "dock", "water", "lake"],
        [
            "{}",
            "bird on {}",
            "bird on a {}",
            "bird and a {}",
            "fowl on {}",
            "fowl on a {}",
            "fowl and a {}",
        ],
    ),
    "celeba": (["male", "man"], [""], ["{}", "{} celebrity"]),
}


def extract_keywords(captions: Sequence[str], top: int = 20) -> List[str]:
    """YAKE keywords of the captions, with the official settings.

    ClipCap captions end with a full stop, so YAKE sees one sentence per caption;
    the stop is added where a captioner leaves it out (BLIP-2), otherwise
    keywords run across captions ("water a bird")."""
    import yake

    if not captions:
        return []
    text = " ".join(c.strip().rstrip(".") + "." for c in captions)
    kw = yake.KeywordExtractor(lan="en", n=3, dedupLim=0.9, top=top, features=None)
    return [w for w, _ in kw.extract_keywords(text)]


def clip_scores(v: torch.Tensor, err: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
    """(K,) mean similarity x100 of each keyword to one class's misclassified
    images minus to its correct ones.  v (N, D) and text (K, D) unit norm."""
    sim = 100.0 * v.float() @ text.float().T
    return sim[err].mean(0) - sim[~err].mean(0)


def specific_keywords(
    scores: Dict[int, Dict[str, float]],
) -> Dict[int, List[str]]:
    """Per class, the keywords with a positive score that are not also positive
    for the other class ("S" in the official output; "M" = in both), best first."""
    pos = {k: {w for w, s in kw.items() if s > 0} for k, kw in scores.items()}
    return {
        k: [
            w
            for w, s in sorted(kw.items(), key=lambda x: -x[1])
            if s > 0 and not any(w in pos[j] for j in pos if j != k)
        ]
        for k, kw in scores.items()
    }


def group_prompts(
    keywords: Sequence[str], class_templates: Sequence[str] = ("{}",)
) -> List[str]:
    """Every template x class template x keyword.  No keywords: the bare
    templates, as the official CelebA group without a bias keyword."""
    return [
        t.format(c.format(w))
        for t in TEMPLATES
        for c in class_templates
        for w in (keywords or [""])
    ]
