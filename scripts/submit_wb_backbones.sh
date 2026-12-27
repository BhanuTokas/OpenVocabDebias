#!/bin/bash
# Waterbirds backbone experiment: DOVE on more backbones, one fixed λ = 10 for
# every backbone (not scaled by embedding size).  Run on the login node from the
# repo root, NOT with sbatch: it only submits jobs (scripts/main_run.sh,
# caption_vocab.sh, caption_prompts.sh, train_confirmed.sh), chained with
# dependencies.  Seeds whose results exist are skipped (FORCE=1 resubmits).
#
#   bash scripts/submit_wb_backbones.sh                    # all three parts
#   PARTS=r50 bash scripts/submit_wb_backbones.sh          # one part
#   DRY_RUN=1 bash scripts/submit_wb_backbones.sh          # print the sbatch lines only
#
# PARTS (default "backbones r50 sweep"):
#   backbones  BACKBONES (default: swin_t convnext_tiny efficientnet_b0 dinov2_vitb14;
#              clip_vit_b16 is defined in clip_debias/models.py but not run unless
#              added here), each with the arms in ARMS (default "erm hand auto dro dro_wd"):
#                erm   ERM                                  main_run.sh METHOD=erm
#                hand  DOVE, hand-written sentence prompts  main_run.sh METHOD=ours LAMBDA=10
#                dro   GroupDRO on CLIP pseudo-groups (of the hand-written sentence
#                      prompts, as in the main table)       main_run.sh METHOD=dro_pseudo
#                dro_wd  the same with weight decay DRO_WD (default 1.0, the
#                      GroupDRO paper's Waterbirds value)   METHOD=dro_pseudo_wd WD=1.0
#                auto  DOVE, automatic: the backbone's own ERM (seed 42, epoch_01.pt)
#                      -> BLIP-2 captions -> discovery (WordNet class-word filter,
#                      class with the most errors accepted) -> train_confirmed.sh LAMBDA=10
#   r50        ResNet-50 at λ 10, replacing the λ 15 runs, on the existing ERM and
#              discovered pair: hand (ours_l10, next to ours_l15) and auto
#              (confirmed_<stem>; the λ 15 runs are confirmed_<stem>_l15)
#   sweep      appendix λ sweep: SWEEP_LAMBDAS (default "5 20"; λ 10 is the main
#              run) on SWEEP_BACKBONES (default "swin_t dinov2_vitb14"), arms
#              SWEEP_ARMS (default auto; also hand).  Waits for that backbone's
#              discovery when it is submitted in the same call.
#
#   SEEDS  default 42 123 456 789 1011 (the Waterbirds main-table seeds), for every part
#
# Results (summary: python scripts/summarize_wb_backbones.py):
#   results_main/wb_<backbone>/{erm,dro_pseudo,dro_pseudo_wd<WD>,ours_l<λ>}/seed_*/eval_summary.csv
#   results_waterbirds/confirmed_captions_wb_<backbone>_ep1_seed42_wordnet_most[_l<λ>]/seed_*/
#   discovered pairs: results_captions/wb_<backbone>/captions_wb_<backbone>_ep1_seed42_wordnet_most.json
set -euo pipefail
if [ ! -f scripts/main_run.sh ] || [ ! -f discover_biases.py ]; then
    echo "Run from the OpenVocabDebias repo root" >&2
    exit 1
fi
PARTS=${PARTS:-backbones r50 sweep}
BACKBONES=${BACKBONES:-swin_t convnext_tiny efficientnet_b0 dinov2_vitb14}
ARMS=${ARMS:-erm hand auto dro dro_wd}
DRO_WD=${DRO_WD:-1.0}
SEEDS=${SEEDS:-42 123 456 789 1011}
LAMBDA=10
SWEEP_BACKBONES=${SWEEP_BACKBONES:-swin_t dinov2_vitb14}
SWEEP_LAMBDAS=${SWEEP_LAMBDAS:-5 20}
SWEEP_ARMS=${SWEEP_ARMS:-auto}
# Waterbirds runs take 6-15 min on an A100 for every backbone so far; generous limits
T_TRAIN=04:00:00
mkdir -p logs
if [ "${DRY_RUN:-0}" != 1 ]; then
    echo "syncing the uv environment once on the login node (array tasks share it)"
    # The jobs' uv settings: with any other (e.g. under conda), the .venv built
    # here does not match theirs and every task rebuilds it at once on NFS
    # (Stale file handle).
    export PYTHONNOUSERSITE=1 UV_PYTHON_PREFERENCE=only-managed
    uv sync --locked
    # anything the jobs' `uv run` would still change happens here, once
    uv run --locked python -c "import torch, sys; print(sys.executable, 'torch', torch.__version__)"
fi

sub() {  # sub <time> <dependency or -> <seeds or -> VAR=value... -- script: prints the job id
    local time=$1 dep=$2 seeds=$3
    shift 3
    local exports="ALL,ROOT=main,DATASET=wb"
    local cmd=(sbatch --parsable --time="$time")
    if [ "$seeds" != - ]; then
        exports="$exports,SEEDS=$seeds"
        cmd+=(--array=0-$(($(wc -w <<< "$seeds") - 1)))
    fi
    while [ "$1" != -- ]; do exports="$exports,$1"; shift; done
    shift
    cmd+=(--export="$exports")
    [ "$dep" != - ] && cmd+=(--dependency="afterok:$dep")
    cmd+=("$@")
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "${cmd[*]}" >&2
        echo "DRY$RANDOM"
    else
        "${cmd[@]}"
    fi
}

todo_seeds() {  # todo_seeds <results dir holding seed_*/>: seeds of SEEDS not yet evaluated
    local s out=""
    for s in $SEEDS; do
        if [ "${FORCE:-0}" = 1 ] || ! grep -qs best_pseudo_wga.pt "$1/seed_$s/eval_summary.csv"; then
            out="$out $s"
        fi
    done
    echo "${out# }"
}

main_arm() {  # main_arm <backbone> <method dir> VAR=value...: main_run.sh; prints the job id or -
    local bb=$1 name=$2 todo j
    shift 2
    todo=$(todo_seeds "results_main/wb_$bb/$name")
    if [ -z "$todo" ]; then
        echo "  wb_$bb $name: all seeds done" >&2
        echo -
        return
    fi
    j=$(sub "$T_TRAIN" - "$todo" BACKBONE="$bb" "$@" -- scripts/main_run.sh)
    echo "  wb_$bb $name: seeds $todo -> job $j" >&2
    echo "$j"
}

auto_train() {  # auto_train <backbone> <λ> <dependency or ->: train_confirmed.sh on the discovered pair
    local bb=$1 lam=$2 dep=$3 stem res todo j
    stem=captions_wb_${bb}_ep1_seed42_wordnet_most
    res=results_waterbirds/confirmed_${stem}
    [ "$lam" = 10 ] || res=${res}_l${lam}
    todo=$(todo_seeds "$res")
    if [ -z "$todo" ]; then
        echo "  wb_$bb auto λ $lam: all seeds done ($res)" >&2
        return
    fi
    if [ "$dep" = - ] && [ ! -f "results_captions/wb_$bb/$stem.json" ]; then
        echo "  wb_$bb auto λ $lam: no results_captions/wb_$bb/$stem.json and no discovery job" \
            "in this call: submit PARTS=backbones for $bb first" >&2
        exit 1
    fi
    j=$(sub "$T_TRAIN" "$dep" "$todo" BACKBONE="$bb" LAMBDA="$lam" \
        PROMPTS="results_captions/wb_$bb/$stem.json" -- scripts/train_confirmed.sh)
    echo "  wb_$bb auto λ $lam: seeds $todo -> job $j -> $res" >&2
}

declare -A DISCOVERY  # backbone -> discovery job submitted in this call
discovery() {  # discovery <backbone> <ERM job or ->: captions + discovery; sets DISCOVERY[bb]
    local bb=$1 dep=$2 erm stem=captions_wb_${1}_ep1_seed42_wordnet_most
    if [ -f "results_captions/wb_$bb/$stem.json" ] && [ "${FORCE:-0}" != 1 ]; then
        echo "  wb_$bb discovery: found results_captions/wb_$bb/$stem.json" >&2
        DISCOVERY[$bb]=-
        return
    fi
    if [ "$dep" = - ]; then  # no ERM job in this call: its epoch_01.pt must be there
        erm=$(ls -d "checkpoints_main/wb_$bb/erm"/*/seed_42/*/ 2>/dev/null | tail -1 || true)
        if [ -z "$erm" ] || [ ! -f "${erm}epoch_01.pt" ]; then
            echo "  wb_$bb: no ERM seed 42 epoch_01.pt and no ERM job: add erm to ARMS" >&2
            exit 1
        fi
    fi
    if [ ! -f "results_captions/wb_$bb/vocab.txt" ]; then
        dep=$(sub 02:00:00 "$dep" - BACKBONE="$bb" -- scripts/caption_vocab.sh)
        echo "  wb_$bb captions: job $dep" >&2
    fi
    DISCOVERY[$bb]=$(sub 01:00:00 "$dep" - BACKBONE="$bb" -- scripts/caption_prompts.sh)
    echo "  wb_$bb discovery: job ${DISCOVERY[$bb]}" >&2
}

has() { [[ " $1 " == *" $2 "* ]]; }

if has "$PARTS" backbones; then
    echo "== backbones: $BACKBONES   arms: $ARMS   λ $LAMBDA   seeds: $SEEDS"
    for BB in $BACKBONES; do
        J_ERM=-
        has "$ARMS" erm && J_ERM=$(main_arm "$BB" erm METHOD=erm)
        has "$ARMS" hand && main_arm "$BB" "ours_l$LAMBDA" METHOD=ours LAMBDA=$LAMBDA >/dev/null
        has "$ARMS" dro && main_arm "$BB" dro_pseudo METHOD=dro_pseudo >/dev/null
        has "$ARMS" dro_wd &&
            main_arm "$BB" "dro_pseudo_wd$DRO_WD" METHOD=dro_pseudo_wd WD="$DRO_WD" >/dev/null
        if has "$ARMS" auto; then
            discovery "$BB" "$J_ERM"
            auto_train "$BB" "$LAMBDA" "${DISCOVERY[$BB]}"
        fi
    done
fi

if has "$PARTS" r50; then
    echo "== ResNet-50 at λ $LAMBDA (replaces λ 15)   seeds: $SEEDS"
    main_arm resnet50 "ours_l$LAMBDA" METHOD=ours LAMBDA=$LAMBDA >/dev/null
    auto_train resnet50 "$LAMBDA" -
fi

if has "$PARTS" sweep; then
    echo "== λ sweep: $SWEEP_LAMBDAS on $SWEEP_BACKBONES ($SWEEP_ARMS)   seeds: $SEEDS"
    for BB in $SWEEP_BACKBONES; do
        for L in $SWEEP_LAMBDAS; do
            has "$SWEEP_ARMS" hand && main_arm "$BB" "ours_l$L" METHOD=ours LAMBDA="$L" >/dev/null
            has "$SWEEP_ARMS" auto && auto_train "$BB" "$L" "${DISCOVERY[$BB]:--}"
        done
    done
fi
echo "submitted ($PARTS)"
