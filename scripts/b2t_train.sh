#!/bin/bash
#SBATCH -J b2t_train
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Training on Bias-to-Text's keyword groups (scripts/b2t_discover.sh), one
# VARIANT per submission, 3 trainers x 3 seeds = array 0-8:
#   0-2  dro     GroupDRO on the pseudo-groups (B2T's own mitigation)
#   3-5  dro_wd  the same with strong weight decay (WB 1.0, CelebA 0.1: the
#                values of the official B2T scripts)
#   6-8  dove    DOVE's training (whitened decorrelation λ 10 + reweighting), so
#                the discovery step alone is compared with DOVE's
# within each, seeds 42 123 456.  Pseudo-labels by B2T's own zero-shot rule
# (--zs_normalize).  Optimiser, epochs and label-free checkpoint
# selection (best_pseudo_wga.pt, on B2T's own pseudo-groups) as in the main
# tables.
#
#   DATASET  wb | celeba;  CELEBA_ROOT for celeba
#   VARIANT  auto | wordnet | paper (see b2t_discover.py)
#   FORCE=1  retrain a seed that already has results
# Epoch checkpoints are deleted after evaluation.
# Output: results_b2t/<tag>/<variant>_<trainer>/seed_<seed>/eval_summary.csv,
# read with scripts/summarize_b2t.py
#
# Submit from the repo root:
#   mkdir -p logs
#   sbatch --time=01:00:00 --export=ALL,DATASET=wb,VARIANT=auto scripts/b2t_train.sh

module purge
export PATH="$HOME/.local/bin:$PATH"   # uv
set -euo pipefail
export PYTHONNOUSERSITE=1              # keep ~/.local packages out of the env
export UV_PYTHON_PREFERENCE=only-managed  # uv's Python, not Sol's system one
export PYTHONUNBUFFERED=1             # live logs
cd "$SLURM_SUBMIT_DIR"                 # not dirname $0: SLURM runs a spooled copy
if [ ! -f b2t_discover.py ]; then
    echo "Submit from the OpenVocabDebias repo root (b2t_discover.py not found in $PWD)" >&2
    exit 1
fi
: "${DATASET:?set DATASET=wb or DATASET=celeba}" "${VARIANT:?set VARIANT=auto, wordnet or paper}"
TRAINERS=(dro dro_wd dove)
SEEDS=(42 123 456)
TRAINER=${TRAINERS[$((SLURM_ARRAY_TASK_ID / 3))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
TAG=${DATASET}_resnet18
PROMPTS=results_b2t/$TAG/prompts_$VARIANT.json
if [ ! -f "$PROMPTS" ]; then
    echo "no $PROMPTS: run scripts/b2t_discover.sh first (it writes none when B2T" \
         "finds no keyword for $VARIANT)" >&2
    exit 1
fi
if [ "$DATASET" = wb ]; then WD=1.0; else WD=0.1; fi
case $TRAINER in
    dro)    ARGS=(--runs erm --group_dro pseudo) ;;
    dro_wd) ARGS=(--runs erm --group_dro pseudo --weight_decay "$WD") ;;
    dove)   ARGS=(--runs repulse_only --repulse whitened --lambda_repulse 10
                  --group_reweight pseudo) ;;
esac
NAME=${VARIANT}_${TRAINER}
CKPT_DIR=./checkpoints_b2t/$TAG/$NAME
RESULTS_DIR=./results_b2t/$TAG/$NAME/seed_$SEED
if grep -qs best_pseudo_wga.pt "$RESULTS_DIR/eval_summary.csv" && [ "${FORCE:-0}" != 1 ]; then
    echo "$NAME seed $SEED already in $RESULTS_DIR (FORCE=1 to retrain)"
    exit 0
fi
ARGS+=(--zs_normalize --no_lambda_schedules --seeds "$SEED" --backbone resnet18 --extra_prompts "$PROMPTS"
       --checkpoint_dir "$CKPT_DIR" --results_dir "$RESULTS_DIR")
echo "$TAG $NAME seed $SEED"

RUN="uv run --locked python"
if [ "$DATASET" = wb ]; then
    $RUN waterbirds_train.py "${ARGS[@]}" --prompts none --concept_subspace_k 3
    $RUN eval_checkpoints.py "$CKPT_DIR"/*/seed_"$SEED" --out "$RESULTS_DIR/eval_summary.csv"
elif [ "$DATASET" = celeba ]; then
    : "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
    WORKERS=${SLURM_CPUS_PER_TASK:-8}
    $RUN train.py "${ARGS[@]}" --celeba_root "$CELEBA_ROOT" --target_attr Blond_Hair \
        --concept_attr Male --prompt_attrs \
        --epochs 10 --batch_size 128 --concept_subspace_k 9 --num_workers "$WORKERS"
    $RUN eval_checkpoints.py "$CKPT_DIR"/*/seed_"$SEED" --celeba_root "$CELEBA_ROOT" \
        --num_workers "$WORKERS" --out "$RESULTS_DIR/eval_summary.csv"
else
    echo "DATASET must be wb or celeba" >&2
    exit 1
fi
rm -f "$CKPT_DIR"/*/seed_"$SEED"/*/epoch_*.pt
