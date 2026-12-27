#!/bin/bash
#SBATCH -J samyna_discover
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# SaMyNa discovery (samyna_discover.py).  SaMyNa picks its own epoch of the
# biased model, so it needs every epoch checkpoint, which the main ERM runs no
# longer keep: step 1 trains the main tables' ERM (ResNet-18, seed SEED) again
# into checkpoints_samyna/<tag>/erm with all epochs (skipped if there).  Step 2
# runs discovery -> results_samyna/<tag>/prompts_{auto,wordnet,paper}.json for
# scripts/naming_train.sh.  Step 3 deletes the epoch checkpoints but SaMyNa's t*.
#
#   DATASET wb | celeba,  CELEBA_ROOT for celeba,  SEED (42)
#   CAPTIONER (llava-hf/llava-v1.6-34b-hf, the paper's; about 70 GB downloaded once
#   to the Hugging Face cache, loaded in 8 bit; set HF_HOME to put the cache on
#   /scratch).  Needs bitsandbytes (pyproject.toml).
# Wall time: WB ~1 h (+ the download), CelebA ~4 h (ERM ~2 h, 11 train passes).
#
# Submit from the repo root:
#   mkdir -p logs && sbatch --export=ALL,DATASET=wb scripts/samyna_discover.sh

module purge
export PATH="$HOME/.local/bin:$PATH"   # uv
set -euo pipefail
export PYTHONNOUSERSITE=1              # keep ~/.local packages out of the env
export UV_PYTHON_PREFERENCE=only-managed  # uv's Python, not Sol's system one
export PYTHONUNBUFFERED=1             # live logs
cd "$SLURM_SUBMIT_DIR"                 # not dirname $0: SLURM runs a spooled copy
if [ ! -f samyna_discover.py ]; then
    echo "Submit from the OpenVocabDebias repo root (samyna_discover.py not found in $PWD)" >&2
    exit 1
fi
: "${DATASET:?set DATASET=wb or DATASET=celeba}"
SEED=${SEED:-42}
TAG=${DATASET}_resnet18
WORKERS=${SLURM_CPUS_PER_TASK:-8}
RUN="uv run --locked python"
CKPT=./checkpoints_samyna/$TAG/erm
case $DATASET in
    wb)     WORDS=(bird); DATA_ARGS=()
            TRAIN=(waterbirds_train.py --prompts sentences --concept_subspace_k 3) ;;
    celeba) WORDS=(blond hair)
            : "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
            DATA_ARGS=(--celeba_root "$CELEBA_ROOT")
            TRAIN=(train.py --target_attr Blond_Hair --concept_attr Male --epochs 10
                   --batch_size 128 --concept_subspace_k 9 --num_workers "$WORKERS"
                   --celeba_root "$CELEBA_ROOT") ;;
    *)      echo "DATASET must be wb or celeba" >&2; exit 1 ;;
esac

run_dir() { ls -d "$CKPT"/*/seed_"$SEED"/*/ 2>/dev/null | tail -1 || true; }
ERM=$(run_dir)
if [ -z "$ERM" ] || ! compgen -G "${ERM}epoch_*.pt" >/dev/null; then
    echo "1 ERM: training $TAG seed $SEED with all epoch checkpoints"
    $RUN "${TRAIN[@]}" --runs erm --backbone resnet18 --no_lambda_schedules \
        --seeds "$SEED" --checkpoint_dir "$CKPT" --results_dir "./results_samyna/$TAG/erm"
    ERM=$(run_dir)
else
    echo "1 ERM: found $ERM"
fi

echo "2 discovery"
$RUN samyna_discover.py "$ERM" "${DATA_ARGS[@]}" --target_words "${WORDS[@]}" \
    --captioner "${CAPTIONER:-llava-hf/llava-v1.6-34b-hf}" \
    --clip_cache "checkpoints_schemes/$TAG/clip_train.pt" \
    --num_workers "$WORKERS" --out_dir "results_samyna/$TAG"

echo "3 keeping only the epoch SaMyNa chose"
KEEP=$($RUN -c "import json; print(json.load(open('results_samyna/$TAG/keywords.json'))['epoch'])")
for f in "$ERM"epoch_*.pt; do
    [ "$(basename "$f")" = "$KEEP" ] || rm -f "$f"
done
