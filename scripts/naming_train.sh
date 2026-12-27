#!/bin/bash
#SBATCH -J naming_train
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# DOVE trained on a bias-naming baseline's names (scripts/samyna_discover.sh,
# scripts/disc_discover.sh): the same training as DOVE automatic (whitened
# decorrelation λ 10 + pseudo-group reweighting, label-free selection at
# best_pseudo_wga.pt), only the discovery step differs.  Seeds 42 123 456 =
# array 0-2.
#
#   METHOD   samyna | disc
#   VARIANT  auto | wordnet | paper (paper: SaMyNa only; see the discover scripts)
#   DATASET  wb | celeba;  CELEBA_ROOT for celeba
#   TRAINER  dove (default) | dro (GroupDRO on the pseudo-groups, SaMyNa's own
#            mitigation)
#   FORCE=1  retrain a seed that already has results
# Epoch checkpoints are deleted after evaluation.
# Output: results_<METHOD>/<tag>/<variant>_<trainer>/seed_<seed>/eval_summary.csv,
# read with scripts/summarize_naming.py
#
# Submit from the repo root:
#   mkdir -p logs
#   sbatch --time=01:00:00 --export=ALL,METHOD=samyna,DATASET=wb,VARIANT=auto scripts/naming_train.sh

module purge
export PATH="$HOME/.local/bin:$PATH"   # uv
set -euo pipefail
export PYTHONNOUSERSITE=1              # keep ~/.local packages out of the env
export UV_PYTHON_PREFERENCE=only-managed  # uv's Python, not Sol's system one
export PYTHONUNBUFFERED=1             # live logs
cd "$SLURM_SUBMIT_DIR"                 # not dirname $0: SLURM runs a spooled copy
if [ ! -f waterbirds_train.py ]; then
    echo "Submit from the OpenVocabDebias repo root (waterbirds_train.py not found in $PWD)" >&2
    exit 1
fi
: "${METHOD:?set METHOD=samyna or disc}" "${DATASET:?set DATASET=wb or celeba}" "${VARIANT:?set VARIANT}"
SEEDS=(42 123 456)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
TRAINER=${TRAINER:-dove}
TAG=${DATASET}_resnet18
PROMPTS=results_$METHOD/$TAG/prompts_$VARIANT.json
if [ ! -f "$PROMPTS" ]; then
    echo "no $PROMPTS: run scripts/${METHOD}_discover.sh first (it writes none when" \
         "a class gets no name for $VARIANT)" >&2
    exit 1
fi
case $TRAINER in
    dove) ARGS=(--runs repulse_only --repulse whitened --lambda_repulse 10 --group_reweight pseudo) ;;
    dro)  ARGS=(--runs erm --group_dro pseudo) ;;
    *)    echo "TRAINER must be dove or dro" >&2; exit 1 ;;
esac
NAME=${VARIANT}_${TRAINER}
CKPT_DIR=./checkpoints_$METHOD/$TAG/$NAME
RESULTS_DIR=./results_$METHOD/$TAG/$NAME/seed_$SEED
if grep -qs best_pseudo_wga.pt "$RESULTS_DIR/eval_summary.csv" && [ "${FORCE:-0}" != 1 ]; then
    echo "$METHOD $NAME seed $SEED already in $RESULTS_DIR (FORCE=1 to retrain)"
    exit 0
fi
ARGS+=(--no_lambda_schedules --seeds "$SEED" --backbone resnet18 --extra_prompts "$PROMPTS"
       --checkpoint_dir "$CKPT_DIR" --results_dir "$RESULTS_DIR")
echo "$TAG $METHOD $NAME seed $SEED"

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
