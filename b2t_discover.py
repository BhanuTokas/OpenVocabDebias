#!/usr/bin/env python
"""
b2t_discover.py — Bias-to-Text (Kim et al., CVPR 2024) discovery on an ERM run.

Captions the run's misclassified val images, extracts YAKE keywords per class,
scores them with CLIP and writes keyword groups as prompt files for training
(--extra_prompts).  The steps and settings are those of the official code
(clip_debias/b2t.py).  Differences, all shared with DOVE so that the two are
compared on the same footing: BLIP-2 captions instead of ClipCap, and the
repo's CLIP encoder for the pseudo-labels (official: RN50).

Three prompt files, all "accept": true:
  auto     the class-specific keywords as found: waterbird-error keywords vs
           landbird-error keywords.  No one chooses anything
  wordnet  auto after DOVE's class-word filter (WordNet, --target_words)
  paper    the groups the B2T authors chose by hand, with their templates; this
           is B2T as published, and it uses knowledge of the bias

Usage
-----
    python b2t_discover.py <ERM run dir> --target_words bird \\
        --out_dir results_b2t/wb_resnet18
Outputs in --out_dir: captions.jsonl, keywords.json, prompts_<variant>.json.
"""

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.transforms.functional import to_pil_image

from build_caption_vocab import MEAN, STD, caption_images
from clip_debias.b2t import (
    PAPER_GROUPS,
    clip_scores,
    extract_keywords,
    group_prompts,
    specific_keywords,
)
from clip_debias.clip_oracle import CLIPOracle, concept_margin, embed_dataset
from clip_debias.data import build_dataloaders
from clip_debias.discovery import wordnet_target_words
from clip_debias.waterbirds_data import build_waterbirds_dataloaders
from discover_biases import model_errors, prompt_scores
from eval_checkpoints import load_run_cfg


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run_dir", help="ERM run directory with config.json and --ckpt")
    p.add_argument("--ckpt", default="best.pt", help="the trained model (default)")
    p.add_argument("--celeba_root", default=None)
    p.add_argument("--target_words", nargs="+", required=True, help="class names")
    p.add_argument("--captioner", default="Salesforce/blip2-opt-2.7b")
    p.add_argument("--max_new_tokens", type=int, default=30)
    p.add_argument("--num_keywords", type=int, default=20)
    p.add_argument(
        "--clip_cache",
        default=None,
        help="train CLIP embeddings (checkpoints_schemes/<tag>/clip_train.pt): also "
        "report how well each group pair labels the true bias on train",
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--no_amp", action="store_true")
    return p.parse_args()


def drop_target(keywords, roots):
    """Keywords without a class word: WordNet kinds / parts of the roots, matched
    by prefix as in DOVE's target filter."""
    words = [w.lower() for w in roots] + wordnet_target_words(keywords, roots)
    return [
        k for k in keywords if not any(t.startswith(tuple(words)) for t in k.split())
    ]


def main():
    args = parse_args()
    cfg, dataset, _ = load_run_cfg(
        args.run_dir, SimpleNamespace(**vars(args), dataset="auto")
    )
    build = (
        build_waterbirds_dataloaders if dataset == "waterbirds" else build_dataloaders
    )
    ds = build(cfg)[1].dataset
    y, err = model_errors(args.run_dir, cfg, ds, np.arange(len(ds)), args)
    print(f"{cfg.run_name} seed={cfg.seed} {args.ckpt}: val error {err.mean():.3f}")

    idx = np.flatnonzero(err)
    print(f"  captioning {len(idx)} misclassified val images")
    pil = [to_pil_image((ds[int(i)][0] * STD + MEAN).clamp(0, 1)) for i in idx]
    captions = caption_images(pil, args, cfg.device)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "captions.jsonl"), "w", encoding="utf-8") as f:
        for i, cap in zip(idx, captions):
            f.write(json.dumps(dict(idx=int(i), y=int(y[i]), caption=cap)) + "\n")

    oracle = CLIPOracle(cfg.clip_model, device=cfg.device)
    v, _, c_val = embed_dataset(oracle, ds, num_workers=args.num_workers)
    scores = {}
    for k in (0, 1):
        kw = extract_keywords(
            [c for i, c in zip(idx, captions) if y[i] == k], args.num_keywords
        )
        if not kw:
            print(f"  class {k}: no misclassified images, no keywords")
            scores[k] = {}
            continue
        text = oracle.encode_text([f"a photo of a {w}" for w in kw]).cpu()
        m = torch.from_numpy(y == k)
        s = clip_scores(v[m], torch.from_numpy(err)[m], text)
        scores[k] = {w: round(float(x), 3) for w, x in zip(kw, s)}
        print(f"  class {k} ({int((err & (y == k)).sum())} errors), keyword (score):")
        for w, x in sorted(scores[k].items(), key=lambda t: -t[1]):
            print(f"      {x:+.2f}  {w}")

    found = specific_keywords(scores)
    paper_pos, paper_neg, paper_templates = PAPER_GROUPS[dataset]
    variants = {
        "auto": (found[1], found[0], ["{}"]),
        "wordnet": (
            drop_target(found[1], args.target_words),
            drop_target(found[0], args.target_words),
            ["{}"],
        ),
        "paper": (paper_pos, paper_neg, paper_templates),
    }
    splits = {"val": (v, y, c_val.numpy() & 1)}
    if args.clip_cache and os.path.isfile(args.clip_cache):
        v_tr, y_tr, c_tr = torch.load(args.clip_cache)
        splits["train"] = (v_tr, y_tr.numpy().astype(int), c_tr.numpy() & 1)

    report = {}
    for name, (pos, neg, templates) in variants.items():
        print(f"\n  {name}: {pos}  |  {neg or '(no keyword)'}")
        path = os.path.join(args.out_dir, f"prompts_{name}.json")
        if not pos and not neg:
            print("    no keywords on either side: no prompt file")
            if os.path.isfile(path):
                os.remove(path)  # a stale file would be trained on
            continue
        pp, nn = group_prompts(pos, templates), group_prompts(neg, templates)
        stats = {}
        for split, (vv, yy, cc) in splits.items():
            codes = (concept_margin(oracle, pp, nn, vv, normalize=True) > 0).numpy()
            stats[split] = prompt_scores(codes, cc, yy)
            print(
                f"    (analysis, {split}) labels true {cfg.concept_attr}: balanced "
                f"{stats[split]['prompt_bal']:.3f}, worst cell "
                f"{stats[split]['prompt_worst']:.3f}"
            )
        report[name] = dict(pos=pos, neg=neg, **stats)
        with open(path, "w") as f:
            json.dump(
                dict(
                    method=f"b2t_{name}",
                    run_dir=args.run_dir,
                    ckpt=args.ckpt,
                    split="val",
                    proposals=[
                        dict(
                            name=f"b2t_{name}",
                            accept=True,
                            keywords_pos=pos,
                            keywords_neg=neg,
                            pos=pp,
                            neg=nn,
                        )
                    ],
                ),
                f,
                indent=1,
            )
    with open(os.path.join(args.out_dir, "keywords.json"), "w") as f:
        json.dump(
            dict(captioner=args.captioner, scores=scores, variants=report), f, indent=1
        )
    print(f"\n  written to {args.out_dir}")


if __name__ == "__main__":
    main()
