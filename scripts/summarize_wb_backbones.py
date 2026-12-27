#!/usr/bin/env python
"""
summarize_wb_backbones.py — The Waterbirds backbone table
(scripts/submit_wb_backbones.sh): per backbone, ERM, GroupDRO on CLIP
pseudo-groups, DOVE with hand-written prompts and DOVE automatic, at every λ
found.  Test WGA and accuracy at best_pseudo_wga.pt, mean ± sample sd over
seeds (summarize_main.py prints the population sd).

    python scripts/summarize_wb_backbones.py
    python scripts/summarize_wb_backbones.py --backbones swin_t dinov2_vitb14
"""

import argparse
import glob
import os
import re
import statistics as st

from summarize_main import eval_rows  # newest run's row per seed, as the main tables

BACKBONES = [
    "resnet18",
    "resnet50",
    "vit_b_16",
    "swin_t",
    "convnext_tiny",
    "efficientnet_b0",
    "dinov2_vitb14",
    "clip_vit_b16",
]
AUTO = r"confirmed_captions_wb_{}_ep1_seed42_wordnet_most(?:_l([\d.]+))?"


def cell(rows, key):
    v = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    if not v:
        return "-"
    return f"{st.mean(v):.3f} ± {st.stdev(v) if len(v) > 1 else 0.0:.3f}"


def lam_dirs(pattern, base):
    """{λ: dir} of the folders in base whose name matches pattern, whose group
    1 is λ (no group: 10, the default)."""
    out = {}
    for d in glob.glob(f"{base}/*"):
        m = re.fullmatch(pattern, os.path.basename(d))
        if m and os.path.isdir(d):
            out[float(m.group(1) or 10)] = d
    return dict(sorted(out.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbones", nargs="+", default=BACKBONES)
    a = p.parse_args()
    for bb in a.backbones:
        main_dir = f"results_main/wb_{bb}"
        arms = [
            ("ERM", f"{main_dir}/erm"),
            ("GroupDRO, CLIP pseudo-groups", f"{main_dir}/dro_pseudo"),
            ("GroupDRO, pseudo-groups, wd 1.0", f"{main_dir}/dro_pseudo_wd1.0"),
        ]
        arms += [
            (f"DOVE hand-written, λ {lam:g}", d)
            for lam, d in lam_dirs(r"ours_l([\d.]+)", main_dir).items()
        ]
        arms += [
            (f"DOVE automatic, λ {lam:g}", d)
            for lam, d in lam_dirs(
                AUTO.format(re.escape(bb)), "results_waterbirds"
            ).items()
        ]
        found = [(name, rows) for name, d in arms if (rows := eval_rows(d))]
        if not found:
            continue
        print(f"\n== wb_{bb}  (test, best_pseudo_wga.pt; mean ± sample sd over seeds)")
        for name, rows in found:
            seeds = sorted(int(r["seed"]) for r in rows)
            print(
                f"    {name:<32} WGA {cell(rows, 'worst_group_acc')}"
                f"   acc {cell(rows, 'task_test_acc')}   n={len(rows)} {seeds}"
            )


if __name__ == "__main__":
    main()
