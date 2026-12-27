# Scripts

Every `scripts/*.sh` is a SLURM job (submit from the repo root with `sbatch`)
unless it says "login node", where it is run with `bash` and only submits jobs.
Each script's header lists its variables and outputs. The SLURM header is for
ASU Sol; `logs/` must exist before `sbatch`, and `uv sync --locked` should run
once on the login node after a `git pull`, before array jobs.

## Recommended pipeline

| Script | Purpose |
|---|---|
| `auto_debias.sh` (login node) | the whole recommended recipe: ERM → captions → discovery → training, 3 seeds; `BACKBONE` resnet18 / resnet50 / vit_b_16 |
| `main_run.sh` | one training run per array task; `METHOD=erm` is the ERM whose `epoch_01.pt` discovery reads |
| `caption_vocab.sh` | BLIP-2 caption vocabulary (`build_caption_vocab.py`) → `results_captions/<tag>/vocab.txt` |
| `caption_prompts.sh` | discovery: `FILTER` wordnet/words/partial, `VOCAB_SRC` captions/builtin, `NAMING` corr/cosine; most-errors class accepted → `*_most.json` |
| `train_confirmed.sh` | training on an accepted pair (`PROMPTS`) or a direction (`DIR_CONCEPTS`), 3 seeds, + test evaluation; `BACKBONE`, `LAMBDA` (default 10) |
| `ablate_components.sh` | component ablation on the discovered pair (no decorrelation / no reweighting / no whitening), 3 seeds each; read with `summarize_ablation.py` |
| `eval_8group.sh` | CelebA: score finished runs over 8 (Blond, Male, Young) groups |

## Waterbirds backbone experiment

DOVE on Swin-T, ConvNeXt-T, EfficientNet-B0 and DINOv2 ViT-B/14 (backbones in
`clip_debias/models.py`, `BACKBONE_SPECS`), λ 10 for every backbone, seeds 42
123 456 789 1011.

| Script | Purpose |
|---|---|
| `submit_wb_backbones.sh` (login node) | `PARTS=backbones`: ERM, DOVE hand-written, DOVE automatic (own ERM → captions → discovery), GroupDRO on CLIP pseudo-groups, plain and with weight decay 1.0 (`dro_wd`), per backbone; `PARTS=r50`: ResNet-50 hand-written and automatic at λ 10 (replacing λ 15); `PARTS=sweep`: λ 5 / 20 on `SWEEP_BACKBONES` (default Swin-T, DINOv2); `DRY_RUN=1` prints the jobs |
| `summarize_wb_backbones.py` | per backbone and arm, every λ: test WGA / accuracy, mean ± sample sd |
| `prune_epoch_checkpoints.py` | frees disk: deletes `epoch_XX.pt` of finished runs (those with `best_pseudo_wga.pt`) after writing `val_history.json`; dry run without `--apply`. `train_confirmed.sh` runs it after each evaluated seed; for older runs, e.g. `checkpoints_waterbirds/confirmed_* checkpoints/confirmed_*` |

## Main tables (baselines)

| Script | Purpose |
|---|---|
| `submit_main.sh` (login node) | submits the grid: ERM, ours, GroupDRO, JTT, BAM, DFR, AFR, CLIP probes |
| `main_run.sh`, `main_posthoc.sh` | the training jobs and the post-hoc ones (DFR, AFR, frozen-CLIP probes) it submits |
| `summarize_main.py` | tables (population sd) and `--select` of hyperparameters |

## Discovery analyses

| Script | Purpose |
|---|---|
| `discovery_cf.sh`, `discovery_schemes.sh` | which errors to read: epoch-1 train vs cross-fitting, holdouts, bootstraps; `CLUSTERS`, `ABLATE` |
| `discovery_vocab.sh` | the same errors named from different vocabularies |
| `compare_discovery.py` | agreement between discovery outputs |
| `discover_wb.sh` | earliest version: discovery from val errors of a WB ERM |
| `wb_discovery_controls.sh`, `celeba_discovery_control.sh` | controls: an unrelated prompt pair in place of the discovered one; WB also reweighting only |
| `celeba_young_only.sh` | CelebA with only Young prompted, Male left to discovery |
| `celeba_rounds.sh` (login node), `discover_round2.sh` | CelebA with neither bias given: two rounds of discovery (did not find age) |
| `error_geometry.py` | 2-D view of one class's errors vs corrects in CLIP space (CPU) |
| `wb_core_promote.sh` | core-concept promotion (discovered class features) |

## Earlier method ablations

Kept to reproduce earlier results; none is needed for the recommended recipe.

| Script | Question |
|---|---|
| `wb_sched_control.sh`, `wb_lambda_sweep.sh` | λ schedules (they caused the WB collapse) and the λ sweep (10 chosen) |
| `wb_leace_pgrw.sh`, `celeba_leace_pgrw.sh`, `wb_pseudo_wrep.sh`, `celeba_wrep_grw.sh` | whitened (LEACE) vs orthogonal targets, pseudo-group reweighting, label-free selection |
| `wb_align_ablation.sh`, `wb_cka_align.sh` | alignment terms next to decorrelation (no gain) |
| `wb_raw_repulse.sh`, `wb_cond_repulse.sh`, `wb_propensity.sh` | decorrelation variants and propensity reweighting |
| `wb_sentences.sh`, `wb_r50.sh` | sentence vs word prompts; ResNet-50 |
| `wb_encoder.sh`, `celeba_encoder.sh` | other frozen image-text encoders than CLIP B/32 |
| `celeba_multi.sh`, `celeba_multi_cka.sh`, `celeba_multi_cutoff.sh` | CelebA with Male and Young both prompted (8 groups) |
| `train_run.sh`, `train_ablation*.sh` | early ad-hoc runs (no header) |
