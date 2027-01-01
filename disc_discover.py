#!/usr/bin/env python
"""
disc_discover.py — The discovery step of DISC (Wu et al., ICML 2023) on an ERM
run: per class, the concepts of DISC's concept bank the model is most
sensitive to across environments (clip_debias/disc.py).

DISC's own Waterbirds setting is used where it has one: concept categories
color, texture, nature (scripts/waterbirds.sh), 200 images per concept, SVM
C 0.1, 3 clusters per class, 10 epochs, batch 32, the backbone lr scaled as in
the official code.  DISC has no CelebA setting; there all six categories are
used.  Only class labels and the model's predictions are used.  Differences
from the official code, needed to run discovery without DISC's own training:
the model is the trained ERM throughout (DISC re-learns the CAVs as its model
trains), the per-epoch sensitivities are summed (the paper's cumulative
sensitivity), features of the environments are taken without augmentation,
and the counterfactual relevance filter runs on a seeded --cf_max subset of
train instead of a time limit.

Two prompt files (clip_debias/naming.py), all "accept": true:
  auto     the top --top concepts of each class as found (class 1 vs class 0)
  wordnet  auto after DOVE's class-word filter (WordNet, --target_words)

Usage
-----
    python disc_discover.py <ERM run dir> --concept_bank /path/to/synthetic_concepts \\
        --target_words bird --out_dir results_disc/wb_resnet18
Outputs in --out_dir: concepts.json, prompts_<variant>.json.
"""

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from clip_debias import disc, naming
from clip_debias.clip_oracle import CLIPOracle
from clip_debias.data import build_dataloaders, get_eval_transform
from clip_debias.naming import (
    bias_splits,
    concept_to_phrase,
    drop_target,
    write_variants,
)
from clip_debias.waterbirds_data import build_waterbirds_dataloaders
from error_set import train_eval_dataset
from eval_checkpoints import load_run_cfg


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run_dir", help="ERM run directory with config.json and --ckpt")
    p.add_argument("--ckpt", default="best.pt", help="the trained model (default)")
    p.add_argument("--concept_bank", required=True, help="DISC's synthetic_concepts/")
    p.add_argument(
        "--categories",
        nargs="+",
        default=None,
        choices=list(disc.CATEGORIES),
        help="concept categories (default: DISC's for Waterbirds, all for CelebA)",
    )
    p.add_argument("--n_concept_imgs", type=int, default=200)
    p.add_argument("--c_svm", type=float, default=0.1)
    p.add_argument("--n_clusters", type=int, default=3)
    p.add_argument("--epochs", type=int, default=10, help="sensitivity draws")
    p.add_argument("--disc_batch", type=int, default=32, help="DISC's batch size")
    p.add_argument("--cf_max", type=int, default=5000, help="images for the filter")
    p.add_argument("--top", type=int, default=3, help="names per class")
    p.add_argument("--celeba_root", default=None)
    p.add_argument("--target_words", nargs="+", required=True, help="class names")
    p.add_argument("--clip_cache", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--no_amp", action="store_true")
    return p.parse_args()


class ImageFiles(Dataset):
    def __init__(self, paths):
        self.paths, self.tf = paths, get_eval_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), 0, 0


@torch.no_grad()
def embed_files(model, paths, args):
    device = next(model.parameters()).device
    out = []
    for x, _, _ in DataLoader(
        ImageFiles(paths), batch_size=args.batch_size, num_workers=args.num_workers
    ):
        with torch.autocast(device.type, enabled=not args.no_amp):
            out.append(model(x.to(device))["embed"].float().cpu())
    return torch.cat(out).numpy()


def main():
    args = parse_args()
    cfg, dataset, _ = load_run_cfg(
        args.run_dir, SimpleNamespace(**vars(args), dataset="auto")
    )
    rng = np.random.default_rng(args.seed)
    ds = train_eval_dataset(cfg, dataset)
    probs, emb, model = naming.predict(
        cfg,
        os.path.join(args.run_dir, args.ckpt),
        ds,
        args.batch_size,
        args.num_workers,
        not args.no_amp,
    )
    y = np.array(naming.ds_labels(ds))
    correct = probs.argmax(1) == y
    print(
        f"{cfg.run_name} seed={cfg.seed} {args.ckpt}: train error {1 - correct.mean():.3f}"
    )
    head = model.head
    hw, hb = head.weight.detach().float().cpu(), head.bias.detach().float().cpu()

    # concept bank and CAVs in the model's feature space
    cats = args.categories or disc.DATASET_CATEGORIES[dataset]
    names = disc.bank_concepts(cats)
    dirs = disc.concept_dirs(args.concept_bank, names)
    missing = [n for n in names if n not in dirs]
    if missing:
        print(f"  {len(missing)} concepts not in {args.concept_bank}: {missing}")
    if len(dirs) < 2:
        raise SystemExit(f"no concept bank under {args.concept_bank}")
    feats, skipped = {}, {}
    for n, d in dirs.items():
        files, bad = disc.concept_images(d, args.n_concept_imgs)
        if bad:
            skipped[n] = [os.path.basename(b) for b in bad]
        if len(files) < 2:
            print(f"  {n}: fewer than 2 readable images, left out")
            continue
        feats[n] = embed_files(model, files, args)
    if skipped:
        print(
            f"  skipped {sum(map(len, skipped.values()))} unreadable concept images "
            f"in {len(skipped)} concepts: "
            + ", ".join(f"{n} {len(b)}" for n, b in skipped.items())
        )
    bank, val_acc = disc.learn_cavs(feats, args.c_svm, args.seed)
    print(
        f"  {len(bank.names)} CAVs ({', '.join(cats)}), held-out accuracy "
        f"median {np.median(list(val_acc.values())):.3f}, min {min(val_acc.values()):.3f}"
    )

    # relevance filter (conceptual counterfactuals) on a seeded subset of train
    sub = np.sort(rng.choice(len(y), min(args.cf_max, len(y)), replace=False))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rel = disc.relevant_concepts(
        torch.from_numpy(emb[sub]).to(dev),
        torch.from_numpy(y[sub]).to(dev),
        bank.to(dev),
        hw.to(dev),
        hb.to(dev),
        seed=args.seed,
    )
    for c, (ns, pr) in rel.items():
        print(
            f"  class {c} relevant: "
            + ", ".join(f"{n} {p:.3f}" for n, p in zip(ns, pr.tolist()))
        )

    # environments and cumulative sensitivity
    cluster = disc.cluster_classes(emb, y, correct, args.n_clusters, args.seed)
    classes = sorted(rel)
    idx = {c: [bank.names.index(n) for n in rel[c][0]] for c in classes}
    total = {c: torch.zeros(len(idx[c])) for c in classes}
    emb_t, y_t = torch.from_numpy(emb), torch.from_numpy(y)
    for epoch in range(args.epochs):
        if epoch % 2 == 0:  # DISC re-draws the environments every second epoch
            perm = {c: rng.permutation(args.n_clusters) for c in classes}
            envs = disc.environments(y, cluster, perm)
        tend = []
        for e in envs:
            batch = rng.choice(e, min(args.disc_batch, len(e)), replace=False)
            lr = min(10, int(np.ceil(len(e) / args.disc_batch))) * cfg.lr
            tend.append(
                disc.concept_tendency(bank, emb_t[batch], y_t[batch], hw, hb, lr)
            )
        for c in classes:
            total[c] += disc.class_sensitivity(tend, c, idx[c])
    ranked = {}
    for c in classes:
        order = total[c].argsort(descending=True)
        ranked[c] = [(rel[c][0][i], round(float(total[c][i]), 4)) for i in order]
        print(
            f"  class {c} sensitivity: "
            + ", ".join(f"{n} {s:.3f}" for n, s in ranked[c])
        )

    top = {c: [concept_to_phrase(n) for n, _ in ranked[c][: args.top]] for c in classes}
    variants = {
        "auto": (top.get(1, []), top.get(0, [])),
        "wordnet": (
            drop_target(top.get(1, []), args.target_words),
            drop_target(top.get(0, []), args.target_words),
        ),
    }
    oracle = CLIPOracle(cfg.clip_model, device=cfg.device)
    build = (
        build_waterbirds_dataloaders if dataset == "waterbirds" else build_dataloaders
    )
    splits = bias_splits(
        oracle, build(cfg)[1].dataset, args.clip_cache, args.num_workers
    )
    meta = dict(run_dir=args.run_dir, ckpt=args.ckpt, split="train")
    report = write_variants("disc", variants, args.out_dir, oracle, splits, meta)
    with open(os.path.join(args.out_dir, "concepts.json"), "w") as f:
        json.dump(
            dict(
                categories=cats,
                n_concepts=len(bank.names),
                missing=missing,
                skipped_images=skipped,
                cav_val_acc=val_acc,
                relevant={
                    str(c): dict(zip(ns, pr.tolist())) for c, (ns, pr) in rel.items()
                },
                sensitivity={str(c): r for c, r in ranked.items()},
                variants=report,
            ),
            f,
            indent=1,
        )
    print(f"\n  written to {args.out_dir}")


if __name__ == "__main__":
    main()
