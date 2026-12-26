#!/bin/bash
# The recommended recipe, end to end, with no bias labels and no manual review:
# automatic bias discovery (caption vocabulary + WordNet class-word filter +
# correlation naming + the class with the most errors) and training with
# whitened decorrelation + pseudo-group reweighting, selected label-free
# (best_pseudo_wga.pt).  Seeds 42 123 456.  See docs/discovery.md.
#
# Run on the login node from the repo root (it only submits SLURM jobs, each
# waiting for the one before; steps whose output already exists are skipped):
#
#   DATASET=wb bash scripts/auto_debias.sh
#   DATASET=celeba CELEBA_ROOT=/data/hkerner/Datasets/CelebA bash scripts/auto_debias.sh
#   DATASET=wb BACKBONE=resnet50 bash scripts/auto_debias.sh
#
#   1 ERM, seed 42 (scripts/main_run.sh): its epoch_01.pt is the model whose
#     train errors are read                                       ~10 min / ~2 h
#   2 caption vocabulary (scripts/caption_vocab.sh, BLIP-2)         ~1 h
#   3 discovery (scripts/caption_prompts.sh, FILTER=wordnet)        ~5 min
#   4 training + test evaluation (scripts/train_confirmed.sh)       ~10 min / ~2 h
#
#   BACKBONE   resnet18 (default) | resnet50 | vit_b_16, or for wb one of the
#              backbone experiment's (swin_t, convnext_tiny, efficientnet_b0,
#              dinov2_vitb14; scripts/submit_wb_backbones.sh runs them with 5
#              seeds).  Every step uses it: the errors come from that
#              backbone's ERM, so its captions and discovered pair are its own.
#              Wall times scale with it.
#   LAMBDA     decorrelation weight (default 10 for every backbone; Waterbirds
#              ResNet-50 used 15 before, in folders ending _l15)
#   VOCAB_SRC  captions (default; best on CelebA) | builtin (skips step 2;
#              the built-in phrase list, about as good on Waterbirds)
#   CELEBA_EVAL_ATTRS  CelebA: true attributes scored besides Male (default
#              Young: 8 Blond x Male x Young groups are reported too; the
#              standard 4-group WGA is the wga_attr0 column).  Nothing is
#              hand-prompted either way.
#
# Results: results_waterbirds/confirmed_<stem>[_l<λ>]/seed_*/eval_summary.csv
#          (wb) or results/confirmed_<stem>[_l<λ>]_pa-none_ev-Young/
#          seed_*/eval_summary.csv (celeba), row checkpoint=best_pseudo_wga.pt;
#          the folder is printed below.
# ERM: the main-table run (checkpoints_main) when its epoch_01.pt is there.  If
#      that run exists without it (main_run.sh used to delete it), seed 42 is
#      retrained under checkpoints_auto/ so the main-table row is not
#      overwritten; with no main-table ERM at all it goes to checkpoints_main.
#          The discovered pair is in results_captions/<tag>/<stem>.json.
set -euo pipefail
: "${DATASET:?set DATASET=wb or DATASET=celeba}"
[ -f discover_biases.py ] || { echo "run from the repo root" >&2; exit 1; }
VOCAB_SRC=${VOCAB_SRC:-captions}
BACKBONE=${BACKBONE:-resnet18}
TAG=${DATASET}_${BACKBONE}
case $TAG in   # wall times: ERM / training with the CLIP loss (as scripts/submit_main.sh)
    wb_resnet18)     T_ERM=04:00:00; T_CLIP=06:00:00 ;;
    wb_resnet50)     T_ERM=08:00:00; T_CLIP=12:00:00 ;;
    wb_vit_b_16)     T_ERM=12:00:00; T_CLIP=16:00:00 ;;
    celeba_resnet18) T_ERM=10:00:00; T_CLIP=16:00:00 ;;
    celeba_resnet50) T_ERM=08:00:00; T_CLIP=12:00:00 ;;
    celeba_vit_b_16) T_ERM=08:00:00; T_CLIP=12:00:00 ;;
    wb_swin_t | wb_convnext_tiny | wb_efficientnet_b0 | wb_dinov2_vitb14 | wb_clip_vit_b16)
                     T_ERM=04:00:00; T_CLIP=04:00:00 ;;
    *) echo "no wall times for $TAG (see clip_debias/models.py for the backbones)" >&2; exit 1 ;;
esac
LAMBDA=${LAMBDA:-10}   # every backbone (Waterbirds ResNet-50 used 15 before)
EXPORT="ALL,DATASET=$DATASET,BACKBONE=$BACKBONE"
TRAIN_ENV="ALL,DATASET=$DATASET,BACKBONE=$BACKBONE,LAMBDA=$LAMBDA"
if [ "$DATASET" = celeba ]; then
    : "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
    EXPORT="$EXPORT,CELEBA_ROOT=$CELEBA_ROOT"
    TRAIN_ENV="$TRAIN_ENV,CELEBA_ROOT=$CELEBA_ROOT,CELEBA_PROMPTED=none,CELEBA_EVAL_ATTRS=${CELEBA_EVAL_ATTRS-Young}"
elif [ "$DATASET" != wb ]; then
    echo "DATASET must be wb or celeba" >&2; exit 1
fi
mkdir -p logs
echo "syncing the uv environment once on the login node (array tasks share it)"
# the jobs' uv settings, or every task rebuilds .venv at once (Stale file handle)
export PYTHONNOUSERSITE=1 UV_PYTHON_PREFERENCE=only-managed
uv sync --locked
uv run --locked python -c "import torch, sys; print(sys.executable, 'torch', torch.__version__)"

after() { [ -n "$1" ] && echo "--dependency=afterok:$1" || true; }

# 1  ERM (seed 42); main_run.sh keeps its epoch_01.pt
J=""
erm_dir() { ls -d "checkpoints_$1/$TAG/erm"/*/seed_42/*/ 2>/dev/null | tail -1 || true; }
ROOT=""
for r in main auto; do
    ERM=$(erm_dir $r)
    if [ -n "$ERM" ] && [ -f "${ERM}epoch_01.pt" ]; then ROOT=$r; break; fi
done
if [ -n "$ROOT" ]; then
    echo "1 ERM: found $ERM"
else
    ROOT=main
    [ -f "results_main/$TAG/erm/seed_42/eval_summary.csv" ] && ROOT=auto
    J=$(sbatch --parsable --array=0 --time="$T_ERM"         --export="$EXPORT,METHOD=erm,SEEDS=42,ROOT=$ROOT" scripts/main_run.sh)
    echo "1 ERM: job $J -> checkpoints_$ROOT/$TAG/erm"
fi
EXPORT="$EXPORT,ROOT=$ROOT"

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
RSTEM=$STEM   # train_confirmed.sh's folder name
case $RSTEM in *_${BACKBONE}_*) ;; *) [ "$BACKBONE" = resnet18 ] || RSTEM=${RSTEM}_${BACKBONE} ;; esac
[ "$LAMBDA" = 10 ] || RSTEM=${RSTEM}_l${LAMBDA}
if [ "$DATASET" = wb ]; then
    RES=results_waterbirds/confirmed_$RSTEM
else
    RES=results/confirmed_${RSTEM}_pa-none_ev-${CELEBA_EVAL_ATTRS-Young}
    RES=${RES%_ev-}  # train_confirmed.sh adds no _ev- when nothing extra is evaluated
fi
DONE=0
for s in 42 123 456; do
    grep -qs best_pseudo_wga.pt "$RES/seed_$s/eval_summary.csv" && DONE=$((DONE + 1))
done
if [ "$DONE" = 3 ] && [ "${FORCE:-0}" != 1 ]; then
    echo "4 training: all 3 seeds already in $RES (FORCE=1 to retrain)"
else
    J=$(sbatch --parsable $(after "$J") --time="$T_CLIP"         --export="$TRAIN_ENV,PROMPTS=$PROMPTS" scripts/train_confirmed.sh)
    echo "4 training: job $J (array of 3 seeds) -> $RES"
fi
