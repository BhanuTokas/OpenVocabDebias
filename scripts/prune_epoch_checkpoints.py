#!/usr/bin/env python
"""
prune_epoch_checkpoints.py — Delete the epoch_XX.pt of finished runs, keeping
what is read later.

For every run directory under the given paths that holds epoch_XX.pt files:
  * no best_pseudo_wga.pt (the run did not finish): left as it is;
  * otherwise its per-epoch val metrics (val_acc, val_wga, val_pseudo_wga) are
    written to <run dir>/val_history.json, as scripts/main_run.sh does, and only
    then are the epoch checkpoints deleted.  best.pt, best_wga.pt,
    best_pseudo_wga.pt and config.json are never touched.
Without --apply nothing is written or deleted: it lists what would go and the
total size.

    # e.g. the automatic-discovery runs (scripts/train_confirmed.sh), from the repo root
    python scripts/prune_epoch_checkpoints.py checkpoints_waterbirds/confirmed_* checkpoints/confirmed_*
    python scripts/prune_epoch_checkpoints.py checkpoints_waterbirds/confirmed_* checkpoints/confirmed_* --apply

Do not pass ERM runs whose epoch_01.pt bias discovery or JTT still need
(checkpoints_main/*/erm, jtt1_*, bam1_*): it would delete those too.
"""

import argparse
import glob
import json
import os
import re

import torch

EPOCH = re.compile(r"epoch_\d+\.pt")


def run_dirs(paths):
    dirs = set()
    for p in paths:
        for root, _dirs, files in os.walk(p):
            if any(EPOCH.fullmatch(f) for f in files):
                dirs.add(root)
    return sorted(dirs)


def val_history(epochs):
    hist = {}
    for f in epochs:
        try:
            s = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
            hist[s["epoch"]] = {
                k: s.get(k) for k in ("val_acc", "val_wga", "val_pseudo_wga")
            }
        except Exception as e:  # e.g. cut short by a full disk
            hist[os.path.basename(f)] = {"error": f"{type(e).__name__}: {e}"}
    return hist


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("paths", nargs="+", help="checkpoint folders to search")
    p.add_argument("--apply", action="store_true", help="write and delete")
    a = p.parse_args()
    pruned = kept = n_files = 0
    for d in run_dirs(a.paths):
        epochs = sorted(
            f
            for f in glob.glob(os.path.join(d, "epoch_*.pt"))
            if EPOCH.fullmatch(os.path.basename(f))
        )
        size = sum(os.path.getsize(f) for f in epochs)
        if not os.path.isfile(os.path.join(d, "best_pseudo_wga.pt")):
            print(
                f"  keep  {size / 1e9:6.1f} GB  (unfinished: no best_pseudo_wga.pt)  {d}"
            )
            kept += size
            continue
        pruned += size
        n_files += len(epochs)
        if not a.apply:
            print(f"  prune {size / 1e9:6.1f} GB  ({len(epochs)} epoch files)  {d}")
            continue
        out = os.path.join(d, "val_history.json")
        with open(out, "w") as fh:
            json.dump({"run_dir": d, "epochs": val_history(epochs)}, fh, indent=1)
        for f in epochs:
            os.remove(f)
        print(f"  pruned {size / 1e9:6.1f} GB  ({len(epochs)} files; history -> {out})")
    verb = "pruned" if a.apply else "would prune (pass --apply)"
    print(
        f"{verb} {pruned / 1e9:.0f} GB in {n_files} epoch checkpoints; "
        f"kept {kept / 1e9:.0f} GB of unfinished runs"
    )


if __name__ == "__main__":
    main()
