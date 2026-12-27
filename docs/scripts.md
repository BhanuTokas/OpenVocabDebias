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

## Main tables (baselines)

| Script | Purpose |
|---|---|
| `submit_main.sh` (login node) | submits the grid: ERM, ours, GroupDRO, JTT, BAM, DFR, AFR, CLIP probes |
| `main_run.sh`, `main_posthoc.sh` | the training jobs and the post-hoc ones (DFR, AFR, frozen-CLIP probes) it submits |
| `summarize_main.py` | tables (population sd) and `--select` of hyperparameters |

## Bias-discovery baselines

Bias-to-Text (B2T, Kim et al., CVPR 2024), after the official code. Same as
there: errors of the trained ERM on val, YAKE keywords per class, the CLIP
score, the 80 templates and GroupDRO on the inferred groups. Shared with DOVE
instead: BLIP-2 captions (official: ClipCap), CLIP ViT-B/32 pseudo-labels (RN50),
and the optimiser, epochs and label-free checkpoint selection of the main tables.

| Script | Purpose |
|---|---|
| `b2t_discover.sh` | keywords and prompt files (`b2t_discover.py`) → `results_b2t/<tag>/` |
| `b2t_train.sh` | `VARIANT=auto` (keywords as found), `wordnet` (after DOVE's class-word filter) or `paper` (the groups the authors chose by hand); trainers GroupDRO, GroupDRO with strong weight decay, DOVE's; 3 seeds each |
| `summarize_b2t.py` | keywords, how well they label the true bias, WGA next to DOVE |

Two more naming baselines, trained only with DOVE's training (λ 10, whitened
decorrelation + pseudo-group reweighting), so that only the discovery step
differs from DOVE automatic. Like B2T and DOVE, their discovery uses class labels
and the ERM's predictions only, never group labels.

- **SaMyNa** (Ciranni et al., arXiv 2408.09570; `clip_debias/samyna.py`). As in the paper: the ERM epoch with the most confident train errors, 10 medoids and 10 confident errors per class, LLaVA-NeXT 34B captions (8 bit) with the paper's prompt, frequent words, MiniLM scores above 0.2. The ERM is the repo's (the paper trains its own). Variants: `auto` (keywords as found), `wordnet` (after DOVE's class-word filter), `paper` (the keywords the paper reports).
- **DISC** (Wu et al., ICML 2023; `clip_debias/disc.py`). The discovery step of the official code, run on the main ERM: CAVs of DISC's 224-concept bank, a counterfactual relevance filter, per-class environments (UMAP + GMM) and the concept sensitivity, summed over 10 draws. The top 3 concepts per class are the names. Categories: DISC's for Waterbirds (color, texture, nature), all six for CelebA, which DISC never ran. Variants: `auto`, `wordnet`.

| Script | Purpose |
|---|---|
| `submit_naming.sh` (login node) | discovery, then DOVE training on every variant, WB and CelebA, seeds 42 123 456; `DRY_RUN=1` prints the jobs |
| `samyna_discover.sh` | retrains the ERM keeping every epoch (SaMyNa picks one), then `samyna_discover.py` → `results_samyna/<tag>/prompts_*.json` |
| `disc_concept_bank.sh` (login node) | downloads DISC's concept bank (Google Drive) to `CONCEPT_BANK`, e.g. on /scratch |
| `disc_discover.sh` | `disc_discover.py` → `results_disc/<tag>/prompts_*.json` |
| `naming_train.sh` | DOVE (or `TRAINER=dro`) on one method's variant, 3 seeds |
| `summarize_naming.py` | names, how well they label the true bias, WGA and the paired difference from DOVE automatic; B2T's DOVE rows too |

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
