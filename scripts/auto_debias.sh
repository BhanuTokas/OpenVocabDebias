#!/bin/bash
# The recommended recipe, end to end, with no bias labels and no manual review:
# automatic bias discovery (caption vocabulary + WordNet class-word filter +
# correlation naming + the class with the most errors) and training with
# whitened decorrelation + pseudo-group reweighting, selected label-free
# (best_pseudo_wga.pt).  ResNet-18, seeds 42 123 456.  See docs/discovery.md.
#
# Run on the login node from the repo root (it only submits SLURM jobs, each
# waiting for the one before; steps whose output already exists are skipped):
#
#   DATASET=wb bash scripts/auto_debias.sh
#   DATASET=celeba CELEBA_ROOT=/data/hkerner/Datasets/CelebA bash scripts/auto_debias.sh
#
#   1 ERM, seed 42 (scripts/main_run.sh): its epoch_01.pt is the model whose
#     train errors are read                                       ~10 min / ~2 h
#   2 caption vocabulary (scripts/caption_vocab.sh, BLIP-2)         ~1 h
#   3 discovery (scripts/caption_prompts.sh, FILTER=wordnet)        ~5 min
#   4 training + test evaluation (scripts/train_confirmed.sh)       ~10 min / ~2 h
#
#   VOCAB_SRC  captions (default; best on CelebA) | builtin (skips step 2;
#              the built-in phrase list, about as good on Waterbirds)
#   CELEBA_EVAL_ATTRS  CelebA: true attributes scored besides Male (default
#              Young: 8 Blond x Male x Young groups are reported too; the
#              standard 4-group WGA is the wga_attr0 column).  Nothing is
#              hand-prompted either way.
#
# Results: results_waterbirds/confirmed_<stem>/seed_*/eval_summary.csv (wb) or
#          results/confirmed_<stem>_pa-none_ev-Young/seed_*/eval_summary.csv
#          (celeba), row checkpoint=best_pseudo_wga.pt; <stem> is printed below.
#          The discovered pair is in results_captions/<tag>/<stem>.json.
set -euo pipefail
: "${DATASET:?set DATASET=wb or DATASET=celeba}"
[ -f discover_biases.py ] || { echo "run from the repo root" >&2; exit 1; }
VOCAB_SRC=${VOCAB_SRC:-captions}
TAG=${DATASET}_resnet18
EXPORT="ALL,DATASET=$DATASET,BACKBONE=resnet18"
TRAIN_ENV="ALL,DATASET=$DATASET"
if [ "$DATASET" = celeba ]; then
    : "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
    EXPORT="$EXPORT,CELEBA_ROOT=$CELEBA_ROOT"
    TRAIN_ENV="$TRAIN_ENV,CELEBA_ROOT=$CELEBA_ROOT,CELEBA_PROMPTED=none,CELEBA_EVAL_ATTRS=${CELEBA_EVAL_ATTRS-Young}"
elif [ "$DATASET" != wb ]; then
    echo "DATASET must be wb or celeba" >&2; exit 1
fi
mkdir -p logs
echo "syncing the uv environment once on the login node (array tasks share it)"
uv sync --locked

after() { [ -n "$1" ] && echo "--dependency=afterok:$1" || true; }

# 1  ERM (seed 42); main_run.sh keeps its epoch_01.pt
J=""
ERM=$(ls -d "checkpoints_main/$TAG/erm"/*/seed_42/*/ 2>/dev/null | tail -1 || true)
if [ -n "$ERM" ] && [ -f "${ERM}epoch_01.pt" ]; then
    echo "1 ERM: found $ERM"
else
    J=$(sbatch --parsable --array=0 --export="$EXPORT,METHOD=erm,SEEDS=42" scripts/main_run.sh)
    echo "1 ERM: job $J"
fi

# 2  caption vocabulary
if [ "$VOCAB_SRC" = captions ]; then
    if [ -f "results_captions/$TAG/vocab.txt" ]; then
        echo "2 captions: found results_captions/$TAG/vocab.txt"
    else
        J=$(sbatch --parsable $(after "$J") --export="$EXPORT" scripts/caption_vocab.sh)
        echo "2 captions: job $J"
    fi
fi

# 3  discovery
STEM=${VOCAB_SRC}_${TAG}_ep1_seed42_wordnet_most
PROMPTS=results_captions/$TAG/$STEM.json
if [ -f "$PROMPTS" ]; then
    echo "3 discovery: found $PROMPTS"
else
    J=$(sbatch --parsable $(after "$J") --export="$EXPORT,VOCAB_SRC=$VOCAB_SRC" scripts/caption_prompts.sh)
    echo "3 discovery: job $J -> $PROMPTS"
fi

# 4  training (3 seeds) and test evaluation; FORCE=1 retrains finished seeds
if [ "$DATASET" = wb ]; then
    RES=results_waterbirds/confirmed_$STEM
else
    RES=results/confirmed_${STEM}_pa-none_ev-${CELEBA_EVAL_ATTRS-Young}
    RES=${RES%_ev-}  # train_confirmed.sh adds no _ev- when nothing extra is evaluated
fi
DONE=0
for s in 42 123 456; do
    grep -qs best_pseudo_wga.pt "$RES/seed_$s/eval_summary.csv" && DONE=$((DONE + 1))
done
if [ "$DONE" = 3 ] && [ "${FORCE:-0}" != 1 ]; then
    echo "4 training: all 3 seeds already in $RES (FORCE=1 to retrain)"
else
    J=$(sbatch --parsable $(after "$J") --export="$TRAIN_ENV,PROMPTS=$PROMPTS" scripts/train_confirmed.sh)
    echo "4 training: job $J (array of 3 seeds) -> $RES"
fi
