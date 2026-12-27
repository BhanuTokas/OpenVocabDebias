#!/bin/bash
#SBATCH -J disc_discover
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# DISC discovery (disc_discover.py) on the main ERM run, seed 42 (best.pt, as
# for Bias-to-Text): CAVs of DISC's concept bank in the ERM's feature space,
# counterfactual relevance, per-class environments, cumulative sensitivity ->
# results_disc/<tag>/prompts_{auto,wordnet}.json for scripts/naming_train.sh.
#
#   DATASET wb | celeba,  CELEBA_ROOT for celeba,  SEED (42),  ROOT of the ERM runs (main)
#   CONCEPT_BANK  the unpacked concept bank (scripts/disc_concept_bank.sh)
# Needs umap-learn (pyproject.toml).  CelebA: UMAP of ~140k features per class
# takes a while on the CPUs.
#
# Submit from the repo root:
#   mkdir -p logs && sbatch --export=ALL,DATASET=wb,CONCEPT_BANK=/scratch/$USER/disc_concepts scripts/disc_discover.sh

module purge
export PATH="$HOME/.local/bin:$PATH"   # uv
set -euo pipefail
export PYTHONNOUSERSITE=1              # keep ~/.local packages out of the env
export UV_PYTHON_PREFERENCE=only-managed  # uv's Python, not Sol's system one
export PYTHONUNBUFFERED=1             # live logs
cd "$SLURM_SUBMIT_DIR"                 # not dirname $0: SLURM runs a spooled copy
if [ ! -f disc_discover.py ]; then
    echo "Submit from the OpenVocabDebias repo root (disc_discover.py not found in $PWD)" >&2
    exit 1
fi
: "${DATASET:?set DATASET=wb or DATASET=celeba}" "${CONCEPT_BANK:?set CONCEPT_BANK (scripts/disc_concept_bank.sh)}"
[ -d "$CONCEPT_BANK" ] || { echo "no $CONCEPT_BANK" >&2; exit 1; }
TAG=${DATASET}_resnet18
SEED=${SEED:-42}
case $DATASET in
    wb)     WORDS=(bird); DATA_ARGS=() ;;
    celeba) WORDS=(blond hair)
            : "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
            DATA_ARGS=(--celeba_root "$CELEBA_ROOT") ;;
    *)      echo "DATASET must be wb or celeba" >&2; exit 1 ;;
esac
ERM=$(ls -d "./checkpoints_${ROOT:-main}/${TAG}/erm"/*/seed_"$SEED"/*/ 2>/dev/null | tail -1 || true)
if [ -z "$ERM" ] || [ ! -f "${ERM}best.pt" ]; then
    echo "no best.pt of the main ERM run (seed $SEED) for $TAG" >&2
    exit 1
fi
uv run --locked python disc_discover.py "$ERM" "${DATA_ARGS[@]}" --concept_bank "$CONCEPT_BANK" \
    --target_words "${WORDS[@]}" --clip_cache "checkpoints_schemes/$TAG/clip_train.pt" \
    --num_workers "${SLURM_CPUS_PER_TASK:-8}" --out_dir "results_disc/$TAG"
