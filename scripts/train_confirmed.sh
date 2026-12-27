#!/bin/bash
#SBATCH -J train_confirmed
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Discovery experiment, stage 2: retrain with the discovered prompt pairs a user
# confirmed ("accept": true in a discover_biases.py proposals file), using the
# same recipe as everywhere else: whitened repulse λ (LAMBDA, default 10) +
# grw_pseudo, one seed per array task.
#
# BACKBONE  resnet18 (default) | resnet50 | vit_b_16, or any of clip_debias/models.py
#          (the wb backbone experiment: swin_t, convnext_tiny, efficientnet_b0,
#          dinov2_vitb14; scripts/submit_wb_backbones.sh).  Other than resnet18, runs
#          get _<BACKBONE> in their folder name unless the PROMPTS file name
#          already carries it (discovery files from that backbone do; the suffix keeps
#          DIR_CONCEPTS runs apart too).  LAMBDA other than 10 adds _l<LAMBDA>.
#          Pass a matching --time: ResNet-50 / ViT CelebA runs need far more
#          than 14 h (scripts/auto_debias.sh sets it).
#
# Recommended (automatic discovery, scripts/auto_debias.sh does this):
#   PROMPTS=results_captions/<tag>/captions_<tag>_ep1_seed42_wordnet_most.json,
#   and for CelebA CELEBA_PROMPTED=none CELEBA_EVAL_ATTRS=Young (the default
#   CELEBA_PROMPTED=Young is an older experiment that hand-prompts Young).
#
#   DATASET=wb      no hand-written prompts at all (--prompts none): the
#                   confirmed pairs replace the place prompts.
#                   Reference: hand-written sentences 0.859, words 0.835.
#   DATASET=celeba  Young prompts + the confirmed pairs (e.g. the discovered
#                   Male pair), evaluated over all 8 (Blond, Male, Young) groups.
#                   Reference: Male + Young hand-prompted 0.827; Young only:
#                   scripts/celeba_young_only.sh.
#
# PROMPTS  the reviewed proposals file (required)
# DECOR_DIRS  optional discover_biases.py <out>_dirs.npz: the decorrelation term
#          uses these error directions (DECOR_MODE replace, the default) or the
#          prompt subspace plus them (add); DECOR_ROWS picks rows (e.g. "0").
#          Pseudo-groups still come from PROMPTS.  Runs go to their own folder.
# DIR_CONCEPTS  optional discover_biases.py <out>_dirs.npz instead of PROMPTS: the
#          error directions themselves are the concepts, no words at all (the
#          decorrelation subspace and the pseudo-groups, from the CLIP projection
#          cut by a mixture fitted on train); DIR_ROWS picks rows (e.g. "0").
# CELEBA_PROMPTED  CelebA library prompts trained alongside PROMPTS (default
#          "Young"; "none" (or "") = the discovered pairs only, evaluated over the 4
#          Blond x Male groups like the main table).  Runs go to their own folder.
# CELEBA_EVAL_ATTRS  true attributes evaluated besides Male (default: the
#          prompted ones); CELEBA_PROMPTED=none CELEBA_EVAL_ATTRS=Young trains
#          with nothing hand-prompted and still reports the 8 groups.
#
# Submit from the repo root:
#   mkdir -p logs
#   DATASET=wb PROMPTS=results/discovery/wb_erm_seed42.json sbatch scripts/train_confirmed.sh
#   DATASET=celeba PROMPTS=results/discovery/celeba_young_only_seed42.json \
#       CELEBA_ROOT=/data/hkerner/Datasets/CelebA sbatch scripts/train_confirmed.sh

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
if [ -z "${PROMPTS:-}" ] && [ -z "${DIR_CONCEPTS:-}" ]; then
    echo "set PROMPTS to the reviewed proposals file (or DIR_CONCEPTS to a _dirs.npz)" >&2
    exit 1
fi
if [ -n "${PROMPTS:-}" ] && ! grep -q '"accept": true' "$PROMPTS"; then
    echo "No accepted proposals in $PROMPTS: review it and set \"accept\": true first" >&2
    exit 1
fi

read -ra SEEDS <<< "${SEEDS:-42 123 456}"   # override, e.g. SEEDS="789 1011" with --array=0-1
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
WORKERS=${SLURM_CPUS_PER_TASK:-8}
CONCEPTS=()
if [ -n "${PROMPTS:-}" ]; then
    STEM=$(basename "$PROMPTS" .json)
    CONCEPTS=(--extra_prompts "$PROMPTS")
else
    STEM=dirs-$(basename "$DIR_CONCEPTS" .npz)
fi
if [ -n "${DIR_CONCEPTS:-}" ]; then
    CONCEPTS+=(--dir_concepts "$DIR_CONCEPTS")
    [ -n "${DIR_ROWS:-}" ] && CONCEPTS+=(--dir_rows $DIR_ROWS)
    STEM=${STEM}_dc${DIR_ROWS:+-r${DIR_ROWS// /}}
fi
DECOR=()
if [ -n "${DECOR_DIRS:-}" ]; then
    DECOR=(--decor_dirs "$DECOR_DIRS" --decor_mode "${DECOR_MODE:-replace}")
    [ -n "${DECOR_ROWS:-}" ] && DECOR+=(--decor_rows $DECOR_ROWS)
    STEM=${STEM}_dd${DECOR_MODE:-replace}${DECOR_ROWS:+-r${DECOR_ROWS// /}}
fi
BACKBONE=${BACKBONE:-resnet18}
LAMBDA=${LAMBDA:-10}
case $STEM in *_${BACKBONE}_*) ;; *) [ "$BACKBONE" = resnet18 ] || STEM=${STEM}_${BACKBONE} ;; esac
[ "$LAMBDA" = 10 ] || STEM=${STEM}_l${LAMBDA}
RECIPE=(--runs repulse_only --repulse whitened --lambda_repulse "$LAMBDA" --group_reweight pseudo
        --backbone "$BACKBONE" --no_lambda_schedules --seeds "$SEED" "${CONCEPTS[@]}" "${DECOR[@]}")

RUN="uv run --locked python"
$RUN -c "import numpy, torch, sys; print(sys.executable); print('numpy', numpy.__version__); print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

if [ "$DATASET" = wb ]; then
    CKPT_DIR=./checkpoints_waterbirds/confirmed_${STEM}
    RESULTS_DIR=./results_waterbirds/confirmed_${STEM}/seed_${SEED}
    $RUN waterbirds_train.py "${RECIPE[@]}" --prompts none --concept_subspace_k 3 \
        --checkpoint_dir "$CKPT_DIR" --results_dir "$RESULTS_DIR"
    $RUN eval_checkpoints.py "$CKPT_DIR"/*/seed_"$SEED" --out "$RESULTS_DIR/eval_summary.csv"
elif [ "$DATASET" = celeba ]; then
    : "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/ when submitting}"
    PROMPTED=${CELEBA_PROMPTED-Young}
    [ "$PROMPTED" = none ] && PROMPTED=""
    EVAL=${CELEBA_EVAL_ATTRS-$PROMPTED}   # true attributes evaluated besides Male
    if [ -n "$EVAL" ]; then
        ATTRS=(--extra_concept_attrs $EVAL --prompt_attrs $PROMPTED)
    else
        ATTRS=(--prompt_attrs $PROMPTED)
    fi
    [ "$PROMPTED" = Young ] || STEM=${STEM}_pa-${PROMPTED:-none}
    [ "$EVAL" = "$PROMPTED" ] || STEM=${STEM}_ev-${EVAL:-none}
    CKPT_DIR=./checkpoints/confirmed_${STEM}
    RESULTS_DIR=./results/confirmed_${STEM}/seed_${SEED}
    $RUN train.py "${RECIPE[@]}" --celeba_root "$CELEBA_ROOT" --target_attr Blond_Hair \
        --concept_attr Male "${ATTRS[@]}" \
        --epochs 10 --batch_size 128 --concept_subspace_k 9 --num_workers "$WORKERS" \
        --checkpoint_dir "$CKPT_DIR" --results_dir "$RESULTS_DIR"
    $RUN eval_checkpoints.py "$CKPT_DIR"/*/seed_"$SEED" --celeba_root "$CELEBA_ROOT" \
        --num_workers "$WORKERS" --out "$RESULTS_DIR/eval_summary.csv"
else
    echo "DATASET must be wb or celeba" >&2
    exit 1
fi

# Evaluated (set -e stops before this otherwise): keep best*.pt and the per-epoch
# val metrics (val_history.json, as scripts/main_run.sh), drop the epoch
# checkpoints, ~10 per run with optimizer state.  Nothing reads them later; left
# in place they filled /data/hkerner (278 GB by 2026-12-27).
$RUN scripts/prune_epoch_checkpoints.py "$CKPT_DIR"/*/seed_"$SEED" --apply
LAST=$(ls -d "$CKPT_DIR"/*/seed_"$SEED"/*/ | tail -1)
[ -f "${LAST}val_history.json" ] && cp "${LAST}val_history.json" "$RESULTS_DIR/"
