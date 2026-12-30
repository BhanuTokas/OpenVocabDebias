#!/bin/bash
#SBATCH -J ablate_components
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Component ablation (paper Q2): the automatic recipe of scripts/train_confirmed.sh
# with one training component removed, the discovered pair fixed.  ResNet-18,
# 5 variants x 3 seeds = array 0-14:
#   0-2   no_decorrelation  pseudo-group reweighting only
#   3-5   no_reweighting    whitened decorrelation (lambda 10) only
#   6-8   no_whitening      decorrelation from centred raw CLIP scores instead of
#                           whitened ones (--repulse raw), + reweighting.  The loss
#                           is a squared correlation, so lambda 10 stays comparable
#   9-11  dro_only          GroupDRO on the pseudo-groups instead of reweighting,
#                           no decorrelation
#   12-14 decor_dro         whitened decorrelation (lambda 10) + GroupDRO instead
#                           of reweighting
#   (9-14 and the first rows: reweighting vs GroupDRO, with and without decorrelation)
# within each, seeds 42 123 456.  Everything else (checkpoint selection by
# best_pseudo_wga.pt, evaluation) is as in train_confirmed.sh; the full recipe's
# runs there are the reference.
#
#   DATASET  wb | celeba;  CELEBA_ROOT for celeba
#   PROMPTS  discovered pair (default: the automatic recipe's file for DATASET)
#   FORCE=1  retrain a seed that already has results
# Epoch checkpoints are deleted after evaluation (~1.4 GB per run).
# Output: results_ablation/<tag>/<ablation>/seed_<seed>/eval_summary.csv
#
# Submit from the repo root, then read with scripts/summarize_ablation.py:
#   mkdir -p logs
#   sbatch --time=01:00:00 --export=ALL,DATASET=wb scripts/ablate_components.sh
#   sbatch --export=ALL,DATASET=celeba,CELEBA_ROOT=/data/hkerner/Datasets/CelebA \
#       scripts/ablate_components.sh
# (--array=9-14 for the GroupDRO variants only; finished seeds are skipped anyway)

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
: "${DATASET:?set DATASET=wb or DATASET=celeba}"
ABLATIONS=(no_decorrelation no_reweighting no_whitening dro_only decor_dro)
SEEDS=(42 123 456)
ABLATION=${ABLATIONS[$((SLURM_ARRAY_TASK_ID / 3))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
TAG=${DATASET}_resnet18

if [ -z "${PROMPTS:-}" ]; then
    STEM=results_captions/$TAG/captions_${TAG}_ep1_seed42_wordnet
    PROMPTS=${STEM}_most.json
    # CelebA: the older file accepted class 0 by hand, which is also the class
    # with the most errors (not so on Waterbirds, so no fallback there)
    if [ ! -f "$PROMPTS" ] && [ "$DATASET" = celeba ]; then PROMPTS=$STEM.json; fi
fi
if ! grep -qs '"accept": true' "$PROMPTS"; then
    echo "no accepted pair in $PROMPTS (run scripts/auto_debias.sh first)" >&2
    exit 1
fi

case $ABLATION in
    no_decorrelation) ARGS=(--runs erm --group_reweight pseudo) ;;
    no_reweighting)   ARGS=(--runs repulse_only --repulse whitened --lambda_repulse 10) ;;
    no_whitening)     ARGS=(--runs repulse_only --repulse raw --lambda_repulse 10
                            --group_reweight pseudo) ;;
    dro_only)         ARGS=(--runs erm --group_dro pseudo) ;;
    decor_dro)        ARGS=(--runs repulse_only --repulse whitened --lambda_repulse 10
                            --group_dro pseudo) ;;
esac
CKPT_DIR=./checkpoints_ablation/$TAG/$ABLATION
RESULTS_DIR=./results_ablation/$TAG/$ABLATION/seed_$SEED
if grep -qs best_pseudo_wga.pt "$RESULTS_DIR/eval_summary.csv" && [ "${FORCE:-0}" != 1 ]; then
    echo "$ABLATION seed $SEED already in $RESULTS_DIR (FORCE=1 to retrain)"
    exit 0
fi
ARGS+=(--no_lambda_schedules --seeds "$SEED" --backbone resnet18 --extra_prompts "$PROMPTS"
       --checkpoint_dir "$CKPT_DIR" --results_dir "$RESULTS_DIR")
echo "$TAG $ABLATION seed $SEED  pair: $PROMPTS"

RUN="uv run --locked python"
if [ "$DATASET" = wb ]; then
    $RUN waterbirds_train.py "${ARGS[@]}" --prompts none --concept_subspace_k 3
    $RUN eval_checkpoints.py "$CKPT_DIR"/*/seed_"$SEED" --out "$RESULTS_DIR/eval_summary.csv"
elif [ "$DATASET" = celeba ]; then
    : "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
    WORKERS=${SLURM_CPUS_PER_TASK:-8}
    # as the automatic recipe: nothing hand-prompted, Young only scored
    $RUN train.py "${ARGS[@]}" --celeba_root "$CELEBA_ROOT" --target_attr Blond_Hair \
        --concept_attr Male --extra_concept_attrs Young --prompt_attrs \
        --epochs 10 --batch_size 128 --concept_subspace_k 9 --num_workers "$WORKERS"
    $RUN eval_checkpoints.py "$CKPT_DIR"/*/seed_"$SEED" --celeba_root "$CELEBA_ROOT" \
        --num_workers "$WORKERS" --out "$RESULTS_DIR/eval_summary.csv"
else
    echo "DATASET must be wb or celeba" >&2
    exit 1
fi
rm -f "$CKPT_DIR"/*/seed_"$SEED"/*/epoch_*.pt
