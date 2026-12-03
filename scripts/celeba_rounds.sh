#!/bin/bash
# CelebA with Young not given: both biases are to be discovered.  Run on the
# login node from the repo root (it only submits jobs):
#
#   CELEBA_ROOT=/data/hkerner/Datasets/CelebA bash scripts/celeba_rounds.sh
#
# For each variant (VARIANTS, default "builtin captions dirs"):
#   round 1  train_confirmed.sh on the first discovered concept, nothing
#            hand-prompted, evaluated over all 8 (Blond, Male, Young) groups
#   round 2  discover_round2.sh: the round-1 model's epoch-1 train errors with
#            that concept removed give the next concept
#   train    train_confirmed.sh on both rounds' concepts, 8 groups
# Results: results/confirmed_<round-1 stem>_pa-none_ev-Young/ and
#          results/confirmed_{rounds_builtin,rounds_captions,dirs-rounds_dirs_dc}_pa-none_ev-Young/
set -euo pipefail
: "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
[ -f discover_biases.py ] || { echo "run from the repo root" >&2; exit 1; }
mkdir -p logs
COMMON="ALL,DATASET=celeba,CELEBA_ROOT=$CELEBA_ROOT,CELEBA_PROMPTED=none,CELEBA_EVAL_ATTRS=Young"
R2=results_rounds/celeba_resnet18
for V in ${VARIANTS:-builtin captions dirs}; do
    case $V in
        builtin)  P=prompts/celeba_ep1_train_seed42.json
                  R1_ENV="PROMPTS=$P"; R2_ENV="R1_PROMPTS=$P"
                  R1=confirmed_$(basename "$P" .json)_pa-none_ev-Young
                  NEXT="PROMPTS=$R2/builtin/rounds_builtin.json" ;;
        captions) P=results_captions/celeba_resnet18/captions_celeba_resnet18_ep1_seed42_wordnet.json
                  R1_ENV="PROMPTS=$P"; R2_ENV="R1_PROMPTS=$P"
                  R1=confirmed_$(basename "$P" .json)_pa-none_ev-Young
                  NEXT="PROMPTS=$R2/captions/rounds_captions.json" ;;
        dirs)     D=results_cf/celeba_resnet18/erm_ep1_train_dirs.npz
                  # the direction with the most errors behind it (as --accept_most_errors)
                  ROW=$(uv run --locked python -c "import numpy as np, sys; print(int(np.argmax(np.load(sys.argv[1])['n_errors'])))" "$D")
                  R1_ENV="DIR_CONCEPTS=$D,DIR_ROWS=$ROW"; R2_ENV="R1_DIRS=$D,R1_ROW=$ROW"
                  R1=confirmed_dirs-$(basename "$D" .npz)_dc-r${ROW}_pa-none_ev-Young
                  NEXT="DIR_CONCEPTS=$R2/dirs/rounds_dirs.npz" ;;
        *) echo "unknown variant $V" >&2; exit 1 ;;
    esac
    J1=$(sbatch --parsable --export="$COMMON,$R1_ENV" scripts/train_confirmed.sh)
    J2=$(sbatch --parsable --dependency=afterok:$J1 --export="ALL,CELEBA_ROOT=$CELEBA_ROOT,VARIANT=$V,R1=$R1,$R2_ENV" scripts/discover_round2.sh)
    J3=$(sbatch --parsable --dependency=afterok:$J2 --export="$COMMON,$NEXT" scripts/train_confirmed.sh)
    echo "$V: round 1 $J1, round-2 discovery $J2, both rounds $J3"
done
