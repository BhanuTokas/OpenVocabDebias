#!/usr/bin/env python
"""Component ablation (scripts/ablate_components.sh) against the full recipe.

    uv run --locked python scripts/summarize_ablation.py

Test WGA at best_pseudo_wga.pt, mean ± sample sd, and the paired difference from
the full recipe on the same seeds.  CelebA: 4 groups (Blond x Male, wga_attr0).
"""

import csv
import glob
import math
import os
import statistics as st

ABLATIONS = [
    "no_decorrelation",
    "no_reweighting",
    "no_whitening",
    "dro_only",
    "decor_dro",
]
STEM = "confirmed_captions_{}_ep1_seed42_wordnet"
FULL = {
    "wb_resnet18": ["results_waterbirds/" + STEM + "_most"],
    # the older CelebA file (no _most) trained on the same class
    "celeba_resnet18": [
        "results/" + STEM + "_most_pa-none_ev-Young",
        "results/" + STEM + "_pa-none_ev-Young",
    ],
}


def load(method_dir):
    """{seed: (wga, acc)}, the newest run of each seed."""
    best = {}
    for f in glob.glob(f"{method_dir}/seed_*/eval_summary.csv"):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                s = int(r["seed"])
                if r["checkpoint"] == "best_pseudo_wga.pt" and (
                    s not in best or r["run_dir"] >= best[s]["run_dir"]
                ):
                    best[s] = r
    return {
        s: (
            float(r.get("wga_attr0") or r["worst_group_acc"]),
            float(r["task_test_acc"]),
        )
        for s, r in best.items()
    }


def mean_sd(v):
    return f"{st.mean(v):.3f}" + (f" ± {st.stdev(v):.3f}" if len(v) > 1 else "")


def main():
    for tag, dirs in FULL.items():
        print(f"\n== {tag}")
        dirs = [d.format(tag) for d in dirs]
        full = next((r for r in map(load, dirs) if r), {})
        rows = [("full", full)]
        rows += [(a, load(os.path.join("results_ablation", tag, a))) for a in ABLATIONS]
        for name, res in rows:
            if not res:
                print(f"  {name:<17} no results")
                continue
            seeds = sorted(res)
            line = (
                f"  {name:<17} WGA {mean_sd([res[s][0] for s in seeds])}"
                f"  acc {st.mean(res[s][1] for s in seeds):.3f}  "
                + " / ".join(f"{s}: {res[s][0]:.3f}" for s in seeds)
            )
            d = [res[s][0] - full[s][0] for s in seeds if s in full]
            if name != "full" and len(d) > 1:
                line += f"  | vs full {st.mean(d):+.3f}"
                if st.stdev(d) > 0:
                    t = st.mean(d) / (st.stdev(d) / math.sqrt(len(d)))
                    line += f", paired t {t:.2f} (n={len(d)})"
            print(line)


if __name__ == "__main__":
    main()
