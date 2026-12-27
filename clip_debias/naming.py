"""
naming.py — From a bias-naming baseline's names to DOVE's training input.

SaMyNa (samyna_discover.py) and DISC (disc_discover.py) name, per class, what
the biased model has learned for it.  The names of the two classes form one
(pos, neg) prompt pair, worded as DOVE words its own discovered phrases
(discovery.as_prompt), and are written as a proposals file for
--extra_prompts, so that only the discovery step differs from DOVE.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Sequence, Tuple

import torch

from .clip_oracle import concept_margin
from .discovery import as_prompt, wordnet_target_words


def concept_to_phrase(name: str) -> str:
    """A concept-bank name as words: "street_s" -> "street" (the _s marks a
    scene in Broden-style names), "chest_of_drawers" -> "chest of drawers"."""
    name = name[:-2] if name.endswith("_s") else name
    return name.replace("_", " ").strip()


def to_prompts(phrases: Sequence[str]) -> List[str]:
    """DOVE's wording of each phrase, without repeats."""
    return list(dict.fromkeys(as_prompt(p) for p in phrases if p))


def drop_target(phrases: Sequence[str], roots: Sequence[str], wn=None) -> List[str]:
    """Phrases without a class word: the roots and the WordNet kinds / parts of
    them, matched by prefix as in DOVE's target filter."""
    words = [w.lower() for w in roots] + wordnet_target_words(list(phrases), roots, wn)
    return [
        p for p in phrases if not any(t.startswith(tuple(words)) for t in p.split())
    ]


def proposals(method: str, name: str, pos: List[str], neg: List[str]) -> dict:
    """The --extra_prompts file content for one accepted pair."""
    return dict(
        method=f"{method}_{name}",
        proposals=[
            dict(
                name=f"{method}_{name}",
                accept=True,
                keywords_pos=list(pos),
                keywords_neg=list(neg),
                pos=to_prompts(pos),
                neg=to_prompts(neg),
            )
        ],
    )


def write_variants(
    method: str,
    variants: Dict[str, Tuple[List[str], List[str]]],
    out_dir: str,
    oracle=None,
    splits: Dict[str, tuple] | None = None,
    meta: dict | None = None,
) -> dict:
    """prompts_<variant>.json per variant (pos phrases, neg phrases) in
    out_dir.  A variant with an empty side gives no file (and a stale one is
    removed): one class named nothing, so there is no pair to train on.  With
    the CLIP oracle and splits {name: (v, y, true concept)}, also how well the
    pair's zero-shot labels follow the true bias (analysis only).  Returns
    {variant: report}."""
    from discover_biases import prompt_scores

    os.makedirs(out_dir, exist_ok=True)
    report = {}
    for name, (pos, neg) in variants.items():
        path = os.path.join(out_dir, f"prompts_{name}.json")
        print(f"\n  {method} {name}: {list(pos)}  |  {list(neg)}")
        if not pos or not neg:
            print("    a class has no name: no prompt file")
            if os.path.isfile(path):
                os.remove(path)
            report[name] = dict(pos=list(pos), neg=list(neg), file=None)
            continue
        content = proposals(method, name, pos, neg)
        content.update(meta or {})
        stats = {}
        for split, (v, y, c) in (splits or {}).items():
            pp, nn = content["proposals"][0]["pos"], content["proposals"][0]["neg"]
            codes = (concept_margin(oracle, pp, nn, v) > 0).numpy()
            stats[split] = prompt_scores(codes, c, y)
            print(
                f"    (analysis, {split}) labels the true bias: balanced "
                f"{stats[split]['prompt_bal']:.3f}, worst cell "
                f"{stats[split]['prompt_worst']:.3f}"
            )
        with open(path, "w") as f:
            json.dump(content, f, indent=1)
        report[name] = dict(pos=list(pos), neg=list(neg), file=path, **stats)
    return report


def ds_labels(ds) -> List[int]:
    """Target labels of a train dataset without loading its images."""
    if hasattr(ds, "ds"):  # Waterbirds (Hugging Face)
        return [int(t) for t in ds.ds["label"]]
    return ds.base.attr[:, ds.target_idx].long().tolist()  # CelebA (torchvision)


@torch.no_grad()
def predict(
    cfg, ckpt: str, ds, batch_size: int = 256, num_workers: int = 4, amp: bool = True
):
    """(softmax outputs (N, C), penultimate features (N, d), the model) of a
    checkpoint on ds, in index order."""
    from torch.utils.data import DataLoader

    from .models import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, num_classes=2)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model_state", state))
    model.to(device).eval()
    probs, feats = [], []
    for batch in DataLoader(ds, batch_size=batch_size, num_workers=num_workers):
        with torch.autocast(device.type, enabled=amp):
            out = model(batch[0].to(device))
        probs.append(out["logits"].float().softmax(1).cpu())
        feats.append(out["embed"].float().cpu())
    return torch.cat(probs).numpy(), torch.cat(feats).numpy(), model


def bias_splits(oracle, val_ds, clip_cache: str | None, num_workers: int = 4) -> dict:
    """{split: (CLIP embeddings, labels, true first concept bit)} for the analysis
    rows: val, and train when the CLIP cache of train exists."""
    from .clip_oracle import embed_dataset

    v, y, c = embed_dataset(oracle, val_ds, num_workers=num_workers)
    out = {"val": (v, y.numpy().astype(int), c.numpy() & 1)}
    if clip_cache and os.path.isfile(clip_cache):
        v_tr, y_tr, c_tr = torch.load(clip_cache)
        out["train"] = (v_tr, y_tr.numpy().astype(int), c_tr.numpy() & 1)
    return out
