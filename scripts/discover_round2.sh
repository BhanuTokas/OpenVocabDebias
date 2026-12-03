#!/bin/bash
#SBATCH -J discover_round2
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Second round of discovery on CelebA, with nothing hand-prompted: round 1 is
# a train_confirmed.sh run on the first discovered concept (CELEBA_PROMPTED=none
# CELEBA_EVAL_ATTRS=Young); its epoch_01.pt errors on train, with that concept
# removed, give the next direction (hoped to be age), named and filtered like
# round 1 (class words from WordNet under "blond hair"), the direction with the
# most errors accepted.  The
# two rounds are then written as one concept file for train_confirmed.sh.
#
#   VARIANT   builtin | captions  (named prompts: R1_PROMPTS, the round-1 file)
#             dirs                (no words: R1_DIRS, the round-1 _dirs.npz, row
#                                  R1_ROW, default 0)
#   R1        the round-1 checkpoint folder under checkpoints/ (confirmed_<stem>)
#   CELEBA_ROOT, SEED (42: the round-1 run read)
#   VARIANT=none removes nothing; RUN_DIR (instead of R1) names any run dir
#   CLUSTERS  up to this many directions per class (analysis only when > 1)
#   SPLIT (train) and CKPT (epoch_01.pt): which errors of the round-1 run.  E.g.
#             SPLIT=val CKPT=best_pseudo_wga.pt reads the trained model's val
#             errors; outputs then get a _<split>_<ckpt> suffix
# Output: results_rounds/celeba_resnet18/<VARIANT>/round2.json (+ _dirs.npz) and
#   rounds_<VARIANT>.json (round 1 + round 2 accepted pairs)  or
#   rounds_dirs.npz (round-1 direction, then round 2's made orthogonal to it)
#
# Submit from the repo root after round 1 (see scripts/celeba_rounds.sh).

module purge
export PATH="$HOME/.local/bin:$PATH"   # uv
set -euo pipefail
export PYTHONNOUSERSITE=1              # keep ~/.local packages out of the env
export UV_PYTHON_PREFERENCE=only-managed  # uv's Python, not Sol's system one
export PYTHONUNBUFFERED=1             # live logs
cd "$SLURM_SUBMIT_DIR"                 # not dirname $0: SLURM runs a spooled copy
if [ ! -f discover_biases.py ]; then
    echo "Submit from the OpenVocabDebias repo root (discover_biases.py not found in $PWD)" >&2
    exit 1
fi
: "${VARIANT:?set VARIANT=builtin, captions, dirs or none}"
: "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
SEED=${SEED:-42}
SPLIT=${SPLIT:-train}
CKPT=${CKPT:-epoch_01.pt}
CLUSTERS=${CLUSTERS:-1}
if [ -z "${RUN_DIR:-}" ]; then
    : "${R1:?set R1 to the round-1 checkpoint folder (or RUN_DIR to a run directory)}"
    RUN_DIR=$(ls -d "checkpoints/$R1"/*/seed_"$SEED"/*/ 2>/dev/null | tail -1 || true)
fi
if [ -z "$RUN_DIR" ] || [ ! -f "${RUN_DIR%/}/$CKPT" ]; then
    echo "no $CKPT in run ${RUN_DIR:-checkpoints/${R1:-}} (seed $SEED)" >&2
    exit 1
fi
OUT=results_rounds/celeba_resnet18/$VARIANT
mkdir -p "$OUT"
SUF=
[ "$SPLIT/$CKPT" = train/epoch_01.pt ] || SUF=_${SPLIT}_${CKPT%.pt}
[ "$CLUSTERS" -gt 1 ] && SUF=${SUF}_k$CLUSTERS
NAME=round2$SUF
ARGS=(--split "$SPLIT" --ckpt "$CKPT" --prompted none --report_truth
      --celeba_root "$CELEBA_ROOT" --num_workers "${SLURM_CPUS_PER_TASK:-8}"
      --target_words blond hair --target_expand wordnet --accept_most_errors
      --extra_truth_attrs Young --clusters "$CLUSTERS")
# its own cache: the cached concept labels must include Young (the discovery
# scheme cache holds Male only, which made the Young correlation NaN)
ARGS+=(--clip_cache results_rounds/celeba_resnet18/clip_${SPLIT}_male_young.pt)
case $VARIANT in
    builtin|captions)
        : "${R1_PROMPTS:?set R1_PROMPTS to the round-1 proposals file}"
        ARGS+=(--remove_prompts "$R1_PROMPTS")
        [ "$VARIANT" = captions ] && ARGS+=(--vocab_file results_captions/celeba_resnet18/vocab.txt) ;;
    dirs)
        : "${R1_DIRS:?set R1_DIRS to the round-1 _dirs.npz}"
        ARGS+=(--remove_dirs "$R1_DIRS" --remove_rows "${R1_ROW:-0}") ;;
    none) ;;  # nothing removed (e.g. RUN_DIR = the ERM run: round 1 with clusters)
    *) echo "VARIANT must be builtin, captions, dirs or none" >&2; exit 1 ;;
esac
RUN="uv run --locked python"
echo "round 1 run: $RUN_DIR"
$RUN discover_biases.py "$RUN_DIR" "${ARGS[@]}" --out "$OUT/$NAME.json"
if [ "$VARIANT" = none ] || [ "$CLUSTERS" -gt 1 ]; then
    echo "analysis only (VARIANT=none or CLUSTERS>1): no combined concept file"
    exit 0
fi

$RUN - "$VARIANT" "$OUT" "${R1_PROMPTS:-}" "${R1_DIRS:-}" "$NAME" "$SUF" "${R1_ROW:-0}" <<'EOF'
import json, sys
import numpy as np
variant, out, r1_prompts, r1_dirs, name, suf, r1_row = sys.argv[1:8]
r2 = json.load(open(f"{out}/{name}.json"))
acc = [p for p in r2["proposals"] if p["accept"]]
for p in acc:
    print("round 2 accepted:", p["pos"], "|", p["neg"], " truth", p.get("truth_corr"))
if variant == "dirs":
    d1 = np.load(r1_dirs)["dirs"][int(r1_row)]
    d1 = d1 / np.linalg.norm(d1)
    r2d = np.load(f"{out}/{name}_dirs.npz")
    d2 = r2d["dirs"][int(np.argmax(r2d["n_errors"]))]  # the accepted (most errors) one
    print(f"cos(round 1, round 2 direction) {float(d1 @ d2):+.3f}")
    d2 = d2 - (d2 @ d1) * d1  # only what round 1 does not already cover
    d2 = d2 / np.linalg.norm(d2)
    np.savez(f"{out}/rounds_dirs{suf}.npz", dirs=np.stack([d1, d2]).astype(np.float32),
             classes=np.array([0, 0]))
    print(f"wrote {out}/rounds_dirs{suf}.npz")
else:
    r1 = json.load(open(r1_prompts))
    keep = [p for p in r1["proposals"] if p.get("accept")]
    note = f"round 1 accepted pairs of {r1_prompts}, then round 2 ({out}/{name}.json)"
    json.dump({"note": note, "proposals": keep + acc}, open(f"{out}/rounds_{variant}{suf}.json", "w"), indent=2)
    print(f"wrote {out}/rounds_{variant}{suf}.json")
EOF
