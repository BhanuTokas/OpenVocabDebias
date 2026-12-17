#!/bin/bash
#SBATCH -J b2t_discover
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Bias-to-Text discovery (b2t_discover.py) on the main ERM run, seed 42: BLIP-2
# captions of its misclassified val images -> YAKE keywords -> CLIP scores ->
# results_b2t/<tag>/prompts_{auto,wordnet,paper}.json for scripts/b2t_train.sh.
#
#   DATASET wb | celeba,  CELEBA_ROOT for celeba,  BACKBONE (resnet18),
#   SEED (42),  ROOT of the ERM runs (main)
#
# Submit from the repo root:
#   mkdir -p logs && sbatch --export=ALL,DATASET=wb scripts/b2t_discover.sh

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
: "${DATASET:?set DATASET=wb or DATASET=celeba}"
TAG=${DATASET}_${BACKBONE:-resnet18}
SEED=${SEED:-42}
ARGS=()
case $DATASET in
    wb)     WORDS=(bird) ;;
    celeba) WORDS=(blond hair)
            : "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
            ARGS=(--celeba_root "$CELEBA_ROOT") ;;
    *)      echo "DATASET must be wb or celeba" >&2; exit 1 ;;
esac
ERM=$(ls -d "./checkpoints_${ROOT:-main}/${TAG}/erm"/*/seed_"$SEED"/*/ 2>/dev/null | tail -1 || true)
if [ -z "$ERM" ] || [ ! -f "${ERM}best.pt" ]; then
    echo "no best.pt of the main ERM run (seed $SEED) for $TAG" >&2
    exit 1
fi
uv run --locked python b2t_discover.py "$ERM" "${ARGS[@]}" --target_words "${WORDS[@]}" \
    --clip_cache "checkpoints_schemes/$TAG/clip_train.pt" \
    --num_workers "${SLURM_CPUS_PER_TASK:-8}" --out_dir "results_b2t/$TAG"
