#!/bin/bash
# Bias-naming baselines in DOVE's training: SaMyNa and DISC discovery, then DOVE
# trained on each variant's names, ResNet-18, seeds 42 123 456.  Run on the login
# node from the repo root (it only submits jobs; training waits for discovery):
#
#   DRY_RUN=1 CELEBA_ROOT=/data/hkerner/Datasets/CelebA CONCEPT_BANK=/scratch/$USER/disc_concepts \
#       bash scripts/submit_naming.sh
#
#   METHODS   default "samyna disc"
#   DATASETS  default "wb celeba";  CELEBA_ROOT for celeba
#   CONCEPT_BANK  DISC's unpacked concept bank (scripts/disc_concept_bank.sh)
#   FORCE=1   rerun discovery and training that already have outputs
# Variants: SaMyNa auto wordnet paper, DISC auto wordnet (see the *_discover.py).
# Summary: python scripts/summarize_naming.py
set -euo pipefail
[ -f samyna_discover.py ] || { echo "run from the repo root" >&2; exit 1; }
METHODS=${METHODS:-samyna disc}
DATASETS=${DATASETS:-wb celeba}
mkdir -p logs
if [ "${DRY_RUN:-0}" != 1 ]; then
    echo "syncing the uv environment once on the login node (array tasks share it)"
    export PYTHONNOUSERSITE=1 UV_PYTHON_PREFERENCE=only-managed  # the jobs' settings
    export PATH="$HOME/.local/bin:$PATH"
    uv sync --locked
    uv run --locked python -c "import torch, sys; print(sys.executable, 'torch', torch.__version__)"
fi

sub() {  # sub <time> <dependency or -> VAR=value... -- [sbatch options] script: prints the job id
    local time=$1 dep=$2
    shift 2
    local exports="ALL"
    while [ "$1" != -- ]; do exports="$exports,$1"; shift; done
    shift
    local cmd=(sbatch --parsable --time="$time" --export="$exports")
    [ "$dep" != - ] && cmd+=(--dependency="afterok:$dep")
    cmd+=("$@")
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "${cmd[*]}" >&2
        echo "DRY$RANDOM"
    else
        "${cmd[@]}"
    fi
}

done_seeds() {  # done_seeds <results dir>: all three seeds evaluated
    local s
    [ "${FORCE:-0}" = 1 ] && return 1
    for s in 42 123 456; do
        grep -qs best_pseudo_wga.pt "$1/seed_$s/eval_summary.csv" || return 1
    done
}

for DATASET in $DATASETS; do
    TAG=${DATASET}_resnet18
    C=(DATASET="$DATASET")
    if [ "$DATASET" = celeba ]; then
        : "${CELEBA_ROOT:?set CELEBA_ROOT for celeba}"
        C+=(CELEBA_ROOT="$CELEBA_ROOT")
        T_DISC_S=08:00:00; T_DISC_D=06:00:00; T_TRAIN=16:00:00
    else
        T_DISC_S=03:00:00; T_DISC_D=02:00:00; T_TRAIN=04:00:00
    fi
    for METHOD in $METHODS; do
        case $METHOD in
            samyna) VARIANTS="auto wordnet paper"; OUT=keywords.json; T=$T_DISC_S; E=() ;;
            disc)   VARIANTS="auto wordnet"; OUT=concepts.json; T=$T_DISC_D
                    : "${CONCEPT_BANK:?set CONCEPT_BANK for disc (scripts/disc_concept_bank.sh)}"
                    E=(CONCEPT_BANK="$CONCEPT_BANK") ;;
            *)      echo "METHOD must be samyna or disc" >&2; exit 1 ;;
        esac
        J=-
        if [ -f "results_$METHOD/$TAG/$OUT" ] && [ "${FORCE:-0}" != 1 ]; then
            echo "== $TAG $METHOD discovery: found results_$METHOD/$TAG/$OUT"
        else
            J=$(sub "$T" - "${C[@]}" "${E[@]}" -- "scripts/${METHOD}_discover.sh")
            echo "== $TAG $METHOD discovery: job $J"
        fi
        for V in $VARIANTS; do
            if done_seeds "results_$METHOD/$TAG/${V}_dove"; then
                echo "   $V: all seeds done"
                continue
            fi
            j=$(sub "$T_TRAIN" "$J" "${C[@]}" METHOD="$METHOD" VARIANT="$V" -- --array=0-2 scripts/naming_train.sh)
            echo "   $V: job $j (seeds 42 123 456)"
        done
    done
done
echo "done"
