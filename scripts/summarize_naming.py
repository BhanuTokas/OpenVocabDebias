#!/usr/bin/env python
"""Bias-naming baselines in DOVE's training (scripts/naming_train.sh, b2t_train.sh).

    uv run --locked python scripts/summarize_naming.py

Per dataset: each baseline's names and how well they label the true bias
(analysis only), then test WGA at best_pseudo_wga.pt (mean ± sample sd; CelebA
over Blond x Male) of DOVE's training on them, with the paired difference from
DOVE automatic on the same seeds.  Every discovery step here uses class labels
and the biased model's predictions only, as DOVE automatic does.
"""

import json
import math
import os
import statistics as st

from summarize_ablation import FULL, load, mean_sd

METHODS = {  # method: (variants, discovery output file, label)
    "samyna": (["auto", "wordnet", "paper"], "keywords.json", "SaMyNa"),
    "disc": (["auto", "wordnet"], "concepts.json", "DISC"),
    "b2t": (["auto", "wordnet", "paper"], "keywords.json", "B2T"),
}


def line(name, res, ref):
    if not res:
        return f"  {name:<30} no results"
    seeds = sorted(res)
    out = (
        f"  {name:<30} WGA {mean_sd([res[s][0] for s in seeds])}  acc "
        f"{st.mean(res[s][1] for s in seeds):.3f}  "
        + " / ".join(f"{s}: {res[s][0]:.3f}" for s in seeds)
    )
    d = [res[s][0] - ref[s][0] for s in seeds if s in ref]
    if ref is not res and len(d) > 1:
        out += f"  | vs DOVE auto {st.mean(d):+.3f}"
        if st.stdev(d) > 0:
            out += f", paired t {st.mean(d) / (st.stdev(d) / math.sqrt(len(d))):.2f}"
    return out


def names(method, tag, out_file):
    path = f"results_{method}/{tag}/{out_file}"
    if not os.path.isfile(path):
        return
    with open(path) as f:
        found = json.load(f)["variants"]
    for v, r in found.items():
        q = r.get("train") or r.get("val")
        how = (
            f"balanced {q['prompt_bal']:.3f}, worst cell {q['prompt_worst']:.3f}"
            if q
            else (
                "no prompt file (a class has no name)"
                if r.get("file", 1) is None
                else "-"
            )
        )
        print(f"    {v}: {r['pos']} | {r['neg']}\n        labels the true bias: {how}")


def main():
    for tag, full in FULL.items():
        print(f"\n== {tag}")
        ref = next((r for r in (load(d.format(tag)) for d in full) if r), {})
        print(line("DOVE automatic (newest run)", ref, ref))
        for method, (variants, out_file, label) in METHODS.items():
            print(f"  -- {label} names")
            names(method, tag, out_file)
            for v in variants:
                res = load(f"results_{method}/{tag}/{v}_dove")
                print(line(f"{label} {v}, DOVE training", res, ref))


if __name__ == "__main__":
    main()
