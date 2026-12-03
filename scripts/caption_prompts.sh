#!/bin/bash
#SBATCH -J caption_prompts
#SBATCH -p public
#SBATCH -q public
#SBATCH -G a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Prompts named from the BLIP-2 caption vocabulary (scripts/caption_vocab.sh)
# instead of the built-in list, for training with scripts/train_confirmed.sh.
# Same errors as prompts/{wb,celeba}_ep1_train_seed42.json: the main ERM run's
# epoch_01.pt on all of train, nothing prompted removed, and the direction of
# the class with the most errors accepted (--accept_most_errors; no review).  Captions name the target freely, so a target filter runs first
# (phrases with a class word are dropped):
#   FILTER=wordnet  (default) the class words are the class names (wb "bird",
#                   celeba "blond hair") plus the caption words WordNet puts
#                   under them as a kind or a part (pelican, duck, beak, wings)
#   FILTER=words    a hand-written list (wb: the bird species and body parts
#                   the captions use, picked by reading them).  WGA .832.
#   FILTER=partial  the hand-written list, and also drop phrases whose score
#                   follows the class more than the bias direction
#                   (--target_filter).  On Waterbirds this drops true place
#                   words (forest, trees, water): place agrees with the class
#                   95% of the time.  WGA .785 vs .835 built-in.
# The dropped phrases are printed and kept in the file ("filtered").
#
#   DATASET wb | celeba,  BACKBONE (resnet18),  CELEBA_ROOT for celeba
#   SEED (42), ROOT of the main ERM runs (main),  TARGET_WORDS overrides the list
#   VOCAB_SRC captions (default) | builtin: the built-in phrase list instead
#   NAMING    corr (default) | cosine (text-cosine retrieval); when set, the
#             output name gets _<NAMING> before _most
# Output: results_captions/<tag>/<VOCAB_SRC>_<tag>_ep1_seed<SEED>_<FILTER>_most.json
#         (FILTER=partial: no _<FILTER>).  Files without _most are older runs
#         that accepted class 0 by hand; on CelebA that is also the class with
#         the most errors, on Waterbirds it is not (19 vs 113 errors).
#
# Submit from the repo root, then train on it once it exists:
#   mkdir -p logs
#   J=$(sbatch --parsable --export=ALL,DATASET=wb scripts/caption_prompts.sh)
#   sbatch --dependency=afterok:$J --export=ALL,DATASET=wb,\
#       PROMPTS=results_captions/wb_resnet18/captions_wb_resnet18_ep1_seed42_wordnet_most.json \
#       scripts/train_confirmed.sh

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
BACKBONE=${BACKBONE:-resnet18}
SEED=${SEED:-42}
ROOT=${ROOT:-main}
TAG=${DATASET}_${BACKBONE}
DATA_ARGS=()
FILTER=${FILTER:-wordnet}
if [ "$DATASET" = wb ]; then
    if [ "$FILTER" = wordnet ]; then
        WORDS=${TARGET_WORDS:-bird}
    else
        WORDS=${TARGET_WORDS:-bird waterbird landbird duck seagull gull loon penguin pelican beak wing neck feather}
    fi
elif [ "$DATASET" = celeba ]; then
    : "${CELEBA_ROOT:?set CELEBA_ROOT to the directory containing celeba/}"
    DATA_ARGS=(--celeba_root "$CELEBA_ROOT")
    WORDS=${TARGET_WORDS:-blond hair}
else
    echo "DATASET must be wb or celeba" >&2
    exit 1
fi
VOCAB_ARGS=()
PREFIX=captions
if [ "${VOCAB_SRC:-captions}" = builtin ]; then
    PREFIX=builtin   # the built-in phrase list, same filter and acceptance rule
else
    VOCAB=results_captions/${TAG}/vocab.txt
    [ -f "$VOCAB" ] || { echo "no $VOCAB: run scripts/caption_vocab.sh first" >&2; exit 1; }
    VOCAB_ARGS=(--vocab_file "$VOCAB")
fi
ERM=$(ls -d "./checkpoints_${ROOT}/${TAG}/erm"/*/seed_"$SEED"/*/ 2>/dev/null | tail -1 || true)
if [ -z "$ERM" ] || [ ! -f "${ERM}epoch_01.pt" ]; then
    echo "no epoch_01.pt of the main ERM run (seed $SEED) for $TAG" >&2
    exit 1
fi
CACHE=()
[ -d "checkpoints_schemes/$TAG" ] && CACHE=(--clip_cache "checkpoints_schemes/$TAG/clip_train.pt")
read -ra WORDS_A <<< "$WORDS"
case $FILTER in
    wordnet) EXTRA=(--target_expand wordnet); SUFFIX=_wordnet ;;
    words)   EXTRA=(); SUFFIX=_words ;;
    partial) EXTRA=(--target_filter); SUFFIX= ;;
    *)       echo "FILTER must be wordnet, words or partial" >&2; exit 1 ;;
esac
uv run --locked python discover_biases.py "$ERM" --ckpt epoch_01.pt --split train \
    --prompted none --report_truth "${DATA_ARGS[@]}" "${CACHE[@]}" \
    --num_workers "${SLURM_CPUS_PER_TASK:-8}" "${VOCAB_ARGS[@]}" \
    --target_words "${WORDS_A[@]}" "${EXTRA[@]}" --accept_most_errors \
    --naming "${NAMING:-corr}" \
    --out "results_captions/${TAG}/${PREFIX}_${TAG}_ep1_seed${SEED}${SUFFIX}${NAMING:+_$NAMING}_most.json"
