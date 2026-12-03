#!/bin/bash
#SBATCH -J eval_8group
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Score finished CelebA runs over the 8 (Blond, Male, Young) groups, whatever
# they trained with (e.g. the main table's ours_l10, which knew only Male):
# eval_checkpoints.py --extra_concept_attrs Young, best_pseudo_wga.pt only.
# worst_group_acc is then the 8-group WGA and wga_attr0 the usual 4-group one.
#
#   RUNS  checkpoint folder(s) to search (default: the main table's ours_l10)
#   OUT   csv (default results_main/celeba_resnet18/ours_l10/eval_8group.csv)
#   CELEBA_ROOT
#
# Submit from the repo root:
#   mkdir -p logs
#   CELEBA_ROOT=/data/hkerner/Datasets/CelebA sbatch scripts/eval_8group.sh

module purge
export PATH="$HOME/.local/bin:$PATH"   # uv
set -euo pipefail
export PYTHONNOUSERSITE=1              # keep ~/.local packages out of the env
export UV_PYTHON_PREFERENCE=only-managed  # uv's Python, not Sol's system one
export PYTHONUNBUFFERED=1             # live logs
cd "$SLURM_SUBMIT_DIR"                 # not dirname $0: SLURM runs a spooled copy
if [ ! -f eval_checkpoints.py ]; then
    echo "Submit from the OpenVocabDebias repo root (eval_checkpoints.py not found in $PWD)" >&2
    exit 1
fi
: "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
RUNS=${RUNS:-checkpoints_main/celeba_resnet18/ours_l10}
OUT=${OUT:-results_main/celeba_resnet18/ours_l10/eval_8group.csv}
read -ra RUNS_A <<< "$RUNS"
uv run --locked python eval_checkpoints.py "${RUNS_A[@]}" --ckpts best_pseudo_wga.pt \
    --extra_concept_attrs Young --celeba_root "$CELEBA_ROOT" \
    --num_workers "${SLURM_CPUS_PER_TASK:-8}" --out "$OUT"
