#!/usr/bin/env python
"""
error_geometry.py — 2-D look at one class's correct vs misclassified train
images in CLIP space, with the same model, split and errors as discovery (the
main ERM run's epoch_01.pt on train, no augmentation).

Panels (one SVG):
  (a) PCA of the class's CLIP image embeddings; colour = correct / error,
      marker = true group (WB place, CelebA Male); arrow = the discovery
      direction (error mean − correct mean) and, dashed, the named pair's text
      direction, both projected into the plane
  (b) the same after projecting out the named-pair direction
  (c) t-SNE (or UMAP, if umap-learn is installed) of (a), with --embed2

Also prints k-means (k = 2..4) cluster sizes for errors and for corrects, each
cluster's true-group mix, before and after removing the named pair, and writes
every image's 2-D coordinates to a CSV.

CPU is enough: CLIP embeddings come from the discovery cache, and only this
class's images go through the ResNet once (errors cached next to the output).

Usage (repo root):
    uv run --locked python scripts/error_geometry.py --dataset wb --cls 1
    uv run --locked python scripts/error_geometry.py --dataset celeba --cls 1 \\
        --celeba_root /data/hkerner/Datasets/CelebA
"""

import argparse
import csv
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clip_debias.clip_oracle import CLIPOracle, embed_dataset  # noqa: E402
from clip_debias.evaluate import extract_features  # noqa: E402
from clip_debias.models import build_model  # noqa: E402
from error_set import train_eval_dataset  # noqa: E402
from eval_checkpoints import load_run_cfg  # noqa: E402

PROMPTS = {
    "wb": "results_captions/wb_resnet18/captions_wb_resnet18_ep1_seed42_wordnet_most.json",
    "celeba": "results_captions/celeba_resnet18/captions_celeba_resnet18_ep1_seed42_wordnet.json",
}
GROUP_NAMES = {"wb": ("land", "water"), "celeba": ("female", "male")}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, choices=["wb", "celeba"])
    p.add_argument(
        "--cls",
        type=int,
        default=1,
        help="class to plot (WB 1 = waterbird, CelebA 1 = blond)",
    )
    p.add_argument("--backbone", default="resnet18")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--run_dir",
        default=None,
        help="default: the main ERM run (checkpoints_main/<tag>/erm)",
    )
    p.add_argument("--ckpt", default="epoch_01.pt")
    p.add_argument(
        "--clip_cache",
        default=None,
        help="default: checkpoints_schemes/<tag>/clip_train.pt",
    )
    p.add_argument(
        "--prompts",
        default=None,
        help="proposals file whose accepted pair is projected out",
    )
    p.add_argument("--celeba_root", default=None)
    p.add_argument("--embed2", default="none", choices=["none", "tsne", "umap"])
    p.add_argument(
        "--max_points",
        type=int,
        default=6000,
        help="points drawn per panel (all errors kept)",
    )
    p.add_argument(
        "--out_dir", default=None, help="default: results_geometry/<tag>_class<cls>"
    )
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def class_errors(cfg, dataset, idx, run_dir, ckpt, args, cache):
    if os.path.isfile(cache):
        z = np.load(cache)
        if np.array_equal(z["idx"], idx):
            print(f"errors from {cache}")
            return z["err"]
    ds = train_eval_dataset(cfg, dataset)
    model = build_model(cfg, num_classes=2)
    state = torch.load(os.path.join(run_dir, ckpt), map_location=cfg.device)
    model.load_state_dict(state.get("model_state", state))
    loader = DataLoader(
        Subset(ds, idx.tolist()),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"predicting {len(idx):,} images on {cfg.device} …")
    f = extract_features(model, loader, cfg.device, use_amp=cfg.amp)
    err = f["preds"] != f["targets"]
    np.savez(cache, idx=idx, err=err)
    return err


def pca2(x):
    mu = x.mean(0)
    _, _, vt = np.linalg.svd(x - mu, full_matrices=False)
    return mu, vt[:2]


def kmeans_report(name, x, c, groups):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    print(f"  {name} (n={len(x):,}, {groups[1]} {c.mean():.0%})")
    for k in (2, 3, 4):
        if len(x) < 2 * k:
            continue
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(xn)
        sil = silhouette_score(xn, lab, sample_size=min(5000, len(xn)), random_state=0)
        parts = [
            f"{int((lab == j).sum()):>6,} ({groups[1]} {c[lab == j].mean():.0%})"
            for j in np.argsort(-np.bincount(lab))
        ]
        print(f"    k={k} silhouette {sil:.3f}:  " + "  ".join(parts))


def svg_panel(ox, oy, size, pts, err, grp, arrows, title, notes, groups):
    pad = 30
    lo, hi = pts.min(0), pts.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    lo, span = lo - 0.03 * span, span * 1.06

    def sx(p):
        return ox + pad + (p[0] - lo[0]) / span[0] * (
            size - 2 * pad
        ), oy + size - pad - (p[1] - lo[1]) / span[1] * (size - 2 * pad)

    out = [
        f'<rect x="{ox}" y="{oy}" width="{size}" height="{size}" fill="#fff" stroke="#ccc"/>',
        f'<text x="{ox + 8}" y="{oy + 18}" font-size="13" font-weight="bold">{title}</text>',
    ]
    for i, note in enumerate(notes):
        out.append(
            f'<text x="{ox + 8}" y="{oy + size + 16 + 14 * i}" font-size="11" fill="#444">{note}</text>'
        )
    order = np.concatenate([np.where(~err)[0], np.where(err)[0]])  # errors on top
    for i in order:
        x, y = sx(pts[i])
        col, op = ("#d62728", 0.8) if err[i] else ("#1f77b4", 0.3)
        if grp[i]:
            out.append(
                f'<rect x="{x - 2.2:.1f}" y="{y - 2.2:.1f}" width="4.4" height="4.4" fill="{col}" fill-opacity="{op}"/>'
            )
        else:
            out.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.3" fill="{col}" fill-opacity="{op}"/>'
            )
    for (a, b), col, dash in arrows:
        (x1, y1), (x2, y2) = sx(a), sx(b)
        da = 'stroke-dasharray="6 4" ' if dash else ""
        out.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="2.5" '
            f'{da}marker-end="url(#ah{col[1:]})"/>'
        )
    return out


def main():
    args = parse_args()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    tag = f"{args.dataset}_{args.backbone}"
    run_dir = (
        args.run_dir
        or sorted(glob.glob(f"checkpoints_main/{tag}/erm/*/seed_{args.seed}/*/"))[-1]
    )
    cfg, dataset, _ = load_run_cfg(
        run_dir,
        SimpleNamespace(
            celeba_root=args.celeba_root,
            dataset="auto",
            backbone=args.backbone,
            target_attr="",
            concept_attr="",
            no_amp=False,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        ),
    )
    cfg.amp = cfg.device == "cuda"
    out_dir = args.out_dir or f"results_geometry/{tag}_class{args.cls}"
    os.makedirs(out_dir, exist_ok=True)
    groups = GROUP_NAMES[args.dataset]

    cache = args.clip_cache or f"checkpoints_schemes/{tag}/clip_train.pt"
    oracle = CLIPOracle(cfg.clip_model, device=cfg.device)
    if os.path.isfile(cache):
        v, labels, c_true = torch.load(cache)
        print(f"CLIP embeddings from {cache}")
    else:
        print(f"no {cache}: embedding train with CLIP on {cfg.device} (slow on CPU)")
        v, labels, c_true = embed_dataset(
            oracle, train_eval_dataset(cfg, dataset), num_workers=args.num_workers
        )
    y, c = labels.numpy().astype(int), (c_true.numpy().astype(int) & 1)
    idx = np.where(y == args.cls)[0]
    err = np.asarray(
        class_errors(
            cfg, dataset, idx, run_dir, args.ckpt, args, f"{out_dir}/errors.npz"
        ),
        bool,
    )
    x, g = v[idx].float().numpy(), c[idx]
    print(
        f"\n{tag} class {args.cls}: {err.sum():,} errors / {len(idx):,}  "
        f"({groups[1]} among errors {g[err].mean():.0%}, among correct {g[~err].mean():.0%})"
    )

    pf = args.prompts or PROMPTS[args.dataset]
    pair = [p for p in json.load(open(pf))["proposals"] if p["accept"]][0]
    with torch.no_grad():
        w = (
            (
                oracle.encode_text(pair["pos"]).mean(0)
                - oracle.encode_text(pair["neg"]).mean(0)
            )
            .float()
            .cpu()
            .numpy()
        )
    w /= np.linalg.norm(w)
    print(f"named pair (class {pair['class']}): {pair['pos']} | {pair['neg']}")

    d = x[err].mean(0) - x[~err].mean(0)
    x_perp = x - np.outer(x @ w, w)
    d_perp = x_perp[err].mean(0) - x_perp[~err].mean(0)
    cos_dw = float(d @ w / np.linalg.norm(d))
    print(
        f"discovery direction: |d| {np.linalg.norm(d):.4f}, cos(d, named pair) {cos_dw:+.3f}, "
        f"|d without pair| / |d| {np.linalg.norm(d_perp) / np.linalg.norm(d):.3f}"
    )
    score_w, score_d = x @ w, x @ (d / np.linalg.norm(d))
    for name, s in (("named-pair score", score_w), ("direction score", score_d)):
        r = np.corrcoef(s, g)[0, 1]
        print(f"  corr({name}, true {groups[1]}) within class {r:+.3f}")

    panels, coords = [], {}
    for key, xx, dd, label in (
        ("a", x, d, "(a) PCA"),
        ("b", x_perp, d_perp, "(b) PCA, named pair projected out"),
    ):
        mu, pcs = pca2(xx)
        p2 = (xx - mu) @ pcs.T
        coords[key] = p2
        c0, c1 = p2[~err].mean(0), p2[err].mean(0)
        frac = np.linalg.norm(pcs @ dd) / np.linalg.norm(dd)
        arrows = [((c0, c1), "#000000", False)]
        notes = [
            f"arrow: error mean − correct mean ({frac:.0%} of it lies in this plane)"
        ]
        if key == "a":
            wp = pcs @ w
            scale = np.linalg.norm(c1 - c0) / (np.linalg.norm(wp) + 1e-8)
            arrows.append(((c0, c0 + wp * scale), "#2ca02c", True))
            notes.append(
                f"dashed: named-pair direction ({np.linalg.norm(wp):.0%} in plane), cos with arrow {cos_dw:+.2f}"
            )
        panels.append((p2, arrows, label, notes))

    if args.embed2 != "none":
        n = len(x)
        sub = (
            np.arange(n)
            if n <= 8000
            else np.sort(np.random.default_rng(0).choice(n, 8000, replace=False))
        )
        try:
            if args.embed2 != "umap":
                raise ImportError
            import umap

            e2 = umap.UMAP(random_state=0).fit_transform(x[sub])
            name = "UMAP"
        except ImportError:
            from sklearn.manifold import TSNE

            e2 = TSNE(2, init="pca", random_state=0).fit_transform(x[sub])
            name = "t-SNE" + (
                " (umap-learn not installed)" if args.embed2 == "umap" else ""
            )
        full = np.full((n, 2), np.nan)
        full[sub] = e2
        coords["e2"] = full
        panels.append((full, [], f"(c) {name} of (a)", [f"{len(sub):,} points"]))

    print(
        "\nk-means on unit CLIP embeddings (largest cluster first; share of true group in each):"
    )
    kmeans_report("errors", x[err], g[err], groups)
    kmeans_report("correct", x[~err], g[~err], groups)
    print(" after projecting out the named pair:")
    kmeans_report("errors", x_perp[err], g[err], groups)
    kmeans_report("correct", x_perp[~err], g[~err], groups)

    rng = np.random.default_rng(0)
    corr_i = np.where(~err)[0]
    keep = np.sort(
        np.concatenate(
            [
                np.where(err)[0],
                rng.choice(
                    corr_i,
                    min(len(corr_i), max(args.max_points - err.sum(), 0)),
                    replace=False,
                ),
            ]
        )
    )
    size, gap = 460, 20
    W = len(panels) * (size + gap) + gap
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{size + 110}" font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="#fafafa"/><defs>',
    ]
    for col in ("000000", "2ca02c"):
        svg.append(
            f'<marker id="ah{col}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="#{col}"/></marker>'
        )
    svg.append("</defs>")
    for i, (p2, arrows, label, notes) in enumerate(panels):
        ok = keep[~np.isnan(p2[keep, 0])]
        svg += svg_panel(
            gap + i * (size + gap),
            40,
            size,
            p2[ok],
            err[ok],
            g[ok],
            arrows,
            label,
            notes,
            groups,
        )
    svg.append(
        f'<text x="{gap}" y="24" font-size="14">{tag} class {args.cls}: {err.sum():,} errors (red) / '
        f'{(~err).sum():,} correct (blue{", subsampled" if len(keep) < len(x) else ""}); '
        f"circle = {groups[0]}, square = {groups[1]}</text></svg>"
    )
    with open(f"{out_dir}/geometry.svg", "w") as f:
        f.write("\n".join(svg))

    with open(f"{out_dir}/coords.csv", "w", newline="") as f:
        wr = csv.writer(f)
        cols = [
            "train_index",
            "y",
            "group",
            "error",
            "pca_x",
            "pca_y",
            "pca_perp_x",
            "pca_perp_y",
            "named_pair_score",
            "direction_score",
        ] + (["e2_x", "e2_y"] if "e2" in coords else [])
        wr.writerow(cols)
        for i in range(len(idx)):
            row = [
                int(idx[i]),
                args.cls,
                int(g[i]),
                int(err[i]),
                *np.round(coords["a"][i], 5),
                *np.round(coords["b"][i], 5),
                round(float(score_w[i]), 5),
                round(float(score_d[i]), 5),
            ]
            if "e2" in coords:
                row += list(np.round(coords["e2"][i], 4))
            wr.writerow(row)
    print(f"\nwrote {out_dir}/geometry.svg and {out_dir}/coords.csv")


if __name__ == "__main__":
    main()
