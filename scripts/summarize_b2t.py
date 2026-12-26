#!/usr/bin/env python
"""Bias-to-Text baseline (scripts/b2t_discover.sh, scripts/b2t_train.sh).

    uv run --locked python scripts/summarize_b2t.py

The keywords found, how well each group pair labels the true bias, and test WGA
at best_pseudo_wga.pt (mean ± sample sd; CelebA over Blond x Male), next to the
same trainers on hand-written prompts and to automatic DOVE.
"""

import json
import os

from summarize_ablation import FULL, load, mean_sd

VARIANTS = ["auto", "wordnet", "paper"]
TRAINERS = ["dro", "dro_wd", "dove"]


def line(name, res):
    if not res:
        return f"  {name:<30} no results"
    return f"  {name:<30} WGA {mean_sd([w for w, _ in res.values()])}  " + " / ".join(
        f"{s}: {res[s][0]:.3f}" for s in sorted(res)
    )


def main():
    for tag, full in FULL.items():
        print(f"\n== {tag}")
        path = f"results_b2t/{tag}/keywords.json"
        if os.path.isfile(path):
            with open(path) as f:
                found = json.load(f)["variants"]
            for v, r in found.items():
                q = r.get("train") or r["val"]
                print(
                    f"  {v}: {r['pos']} | {r['neg']}\n      labels the true bias: "
                    f"balanced {q['prompt_bal']:.3f}, worst cell {q['prompt_worst']:.3f}"
                )
        for v in VARIANTS:
            for t in TRAINERS:
                print(
                    line(f"B2T {v}, {t}", load(f"results_b2t/{tag}/{v}_{t}")),
                )
        wd = "1.0" if tag.startswith("wb") else "0.1"
        print(line("hand-written, dro", load(f"results_main/{tag}/dro_pseudo")))
        print(
            line("hand-written, dro_wd", load(f"results_main/{tag}/dro_pseudo_wd{wd}"))
        )
        runs = [load(d.format(tag)) for d in full]
        print(line("DOVE automatic (newest run)", next((r for r in runs if r), {})))
        # the same with strong weight decay (train_confirmed.sh WD=...)
        wd_dir = full[0].format(tag).replace("_most", f"_most_wd{wd}")
        wd_runs = load(wd_dir)
        if wd_runs:
            print(line(f"DOVE automatic, wd {wd}", wd_runs))


if __name__ == "__main__":
    main()
