# OpenVocabDebias

Experiments for Debiasing Open Vocab concepts in Embeddings (DOVE): zero-shot
concept scrubbing for image classifiers, with CLIP as the concept oracle. No
group or bias labels are used at any stage. The bias is found from the
classifier's own errors and named in words, the model is trained to ignore it,
and checkpoints are selected without bias labels.

**Start here:** [Recommended recipe](#recommended-recipe) runs everything with
one command. [docs/discovery.md](docs/discovery.md) explains each step and the
experiments behind every default. [docs/scripts.md](docs/scripts.md) says which
of the many scripts are current and which are older ablations.

## Method

1. **Discover the bias** (`discover_biases.py`). Train ERM for one epoch and
   take its errors on the train split. Within a class, the direction
   `mean(CLIP image embedding of errors) − mean(of correct)` points at what the
   model gets wrong.
2. **Name it.** Phrases from a vocabulary are ranked by how well their CLIP
   zero-shot scores correlate with that direction. The top 5 at each end form
   a prompt pair, e.g. "forest, tree branch, plants" vs "ocean, beach, shore".
   Phrases naming the target class are dropped first: the class name plus the
   words WordNet puts under it as a kind or a part (pelican, beak, beard, ...).
3. **Train with the pair.** CLIP scores of the pair give
   - **whitened decorrelation** (`--repulse whitened`): a penalty on the
     squared correlation between backbone features and the whitened concept
     scores, and
   - **pseudo-group reweighting** (`--group_reweight pseudo`): balanced
     (class, zero-shot concept) groups.
4. **Select without labels.** `best_pseudo_wga.pt` is the epoch with the best
   worst-group accuracy on val under the CLIP pseudo-groups; it is the
   checkpoint every run reports. `best_wga.pt` (true val groups) is saved only
   as a reference.

Hand-written prompts can replace steps 1–2 (that is "ours" in the main tables).

## Recommended recipe

Automatic discovery with the settings that won our comparisons: **caption
vocabulary + WordNet class-word filter + correlation naming + the class with the
most errors**, trained with **whitened decorrelation (λ 10) + pseudo-group
reweighting**, ResNet-18, 3 seeds. On a SLURM cluster, from the repo root on
the login node:

```bash
DATASET=wb bash scripts/auto_debias.sh
DATASET=celeba CELEBA_ROOT=/path/to/CelebA bash scripts/auto_debias.sh
```

It submits four dependent jobs, skipping any whose output exists: ERM (seed
42), BLIP-2 captions of train images, discovery, then training + test
evaluation for seeds 42 123 456. `VOCAB_SRC=builtin` skips the captioning and
uses the built-in phrase list (as good on Waterbirds, a little worse on CelebA).
`BACKBONE=resnet50` or `BACKBONE=vit_b_16` runs the same recipe on another
backbone (its own ERM errors, captions and discovered pair). λ is 10 for every
backbone; the Waterbirds ResNet-50 rows below are still the earlier λ 15 runs,
which `scripts/submit_wb_backbones.sh` (`PARTS=r50`) reruns at λ 10. ViT-B/16
uses the ResNet learning rate (AdamW 1e-4), untuned. On Waterbirds,
`swin_t`, `convnext_tiny`, `efficientnet_b0` and `dinov2_vitb14` work too: the
backbone experiment (`scripts/submit_wb_backbones.sh`, [docs/scripts.md](docs/scripts.md))
runs all four with 5 seeds. The SLURM header in
`scripts/*.sh` is for ASU Sol (`-p public -G a100:1`); change it for another
cluster.

Results (worst-group accuracy on test at `best_pseudo_wga.pt`, mean ± sample
sd; seeds 42 123 456, or also 789 1011 where 5 seeds is said):

| | Waterbirds | CelebA, 4 groups (Blond × Male) | CelebA, 8 groups (× Young) |
|---|---|---|---|
| ERM | .687 | .587 | |
| Hand-written prompts (ours), 5 seeds | .853 ± .023 | .870 ± .028 | .791 ± .016 (3 seeds) |
| **Automatic: captions + WordNet**, 5 seeds | **.834 ± .016** | **.869 ± .020** | .794 ± .033 (3 seeds) |
| Automatic: built-in list + WordNet | .829 ± .022 | | |
| Automatic, cosine naming instead | .800 ± .030 | .843 ± .031 | .778 ± .070 |
| Automatic, direction only (no words) | .734 ± .011 | .830 ± .059 | .716 ± .084 |

The automatic row averages two runs each of seeds 42 123 456, trained with the
same discovered pair: the two 3-seed means were .835 and .825 on Waterbirds, .889 and .860 on CelebA, and one
CelebA seed moved by .078. Training is not deterministic (AMP), so do not read
much into gaps of a few hundredths between 3-seed means.

Component ablation (`scripts/ablate_components.sh`, same pair; "full" is the
second run; paired t over 3 seeds, significant above 4.3):

| | Waterbirds | CelebA, 4 groups |
|---|---|---|
| full recipe | .825 ± .027 | .860 ± .037 |
| no decorrelation | .747 ± .012 (t -4.7) | .819 ± .056 (t -1.1) |
| no reweighting | .554 ± .086 (t -6.5) | .517 ± .071 (t -5.5) |
| no whitening (raw CLIP scores) | .832 ± .028 (t 0.2) | .852 ± .031 (t -0.4) |

Reweighting matters most, decorrelation adds to it, and whitening has no
measurable effect. λ on Waterbirds (1 / 5 / 10 / 20 / 50): .804 / .832 / .825 /
.856 / .839, flat within seed noise from 5 to 50. λ 10 was fixed, not tuned: the
label-free criterion (val pseudo-group WGA: .760 / .779 / .772 / .812 / .813)
favours 20 to 50.

Other backbones (automatic: captions + WordNet, `BACKBONE=...`; same columns):

| | Waterbirds | CelebA, 4 groups | CelebA, 8 groups |
|---|---|---|---|
| ResNet-50 ERM | .823 | .541 | |
| ResNet-50 hand-written prompts (5 seeds) | .892 ± .017 | .859 ± .030 | |
| **ResNet-50 automatic** (WB λ 15, to be rerun at λ 10; 5 seeds) | **.883 ± .016** | **.873 ± .036** | .807 ± .005 (3 seeds) |
| ViT-B/16 ERM | .738 | .563 | |
| ViT-B/16 hand-written prompts (λ 10; WB 5 seeds) | .871 ± .017 | .883 ± .006 | |
| **ViT-B/16 automatic** (λ 10; WB 5 seeds) | **.842 ± .041** | **.891 ± .019** | |

Automatic minus hand-written prompts, paired by seed: no gap on CelebA (-.001 /
+.015 / +.009 on R18 / R50 / ViT; over all 13 pairs +.007, t = 1.0), but slightly
lower on Waterbirds on every backbone (-.020 / -.008 / -.029). No single
Waterbirds gap is significant; over all 15 pairs it is -.019 (t = -2.6), so a
small real cost there is likely. The
discovered pair itself is stable: ERM seeds 42, 123 and 456 name nearly the same
Waterbirds phrases. Naming the
direction in words clearly helps on Waterbirds, where the raw direction is only
partly aligned with the bias; on CelebA the gain is within seed noise (details in [docs/discovery.md](docs/discovery.md)).

### Without SLURM

The same steps as plain commands (Waterbirds; CelebA flags are in
`scripts/train_confirmed.sh`):

```bash
# 1  ERM; discovery reads its epoch_01.pt
python waterbirds_train.py --runs erm --prompts sentences --concept_subspace_k 3 \
    --no_lambda_schedules --seeds 42 --checkpoint_dir checkpoints_main/wb_resnet18/erm
ERM=<run dir printed by training, holding epoch_01.pt>

# 2  caption vocabulary (BLIP-2, ~15 GB download) -- or skip and drop --vocab_file below
python build_caption_vocab.py $ERM --ckpt epoch_01.pt --out_dir results_captions/wb_resnet18

# 3  discovery: WordNet class-word filter, the class with the most errors accepted
python discover_biases.py $ERM --split train --ckpt epoch_01.pt --prompted none \
    --vocab_file results_captions/wb_resnet18/vocab.txt \
    --target_words bird --target_expand wordnet --accept_most_errors --out proposals.json

# 4  training (one seed) and test evaluation
python waterbirds_train.py --runs repulse_only --repulse whitened --lambda_repulse 10 \
    --group_reweight pseudo --no_lambda_schedules --prompts none --concept_subspace_k 3 \
    --extra_prompts proposals.json --seeds 42 --checkpoint_dir checkpoints_auto
python eval_checkpoints.py checkpoints_auto --out eval_summary.csv
```

For CelebA, use `--target_words blond hair` in step 3, and in step 4
`train.py --target_attr Blond_Hair --concept_attr Male --prompt_attrs`
(nothing hand-prompted; Male only labels the test groups) with
`--epochs 10 --batch_size 128 --concept_subspace_k 9`.

`proposals.json` lists every class's pair with its scores; you can still review
it by hand (edit phrases, change `"accept"`) before training.

## Repository map

| Path | What it is |
|---|---|
| `train.py`, `waterbirds_train.py` | training (CelebA, Waterbirds); `--runs` picks the method, `RUN_FACTORIES` lists them |
| `clip_debias/` | the library: data, models, losses, trainer, CLIP oracle, discovery, evaluation |
| `discover_biases.py` | bias discovery: errors → directions → named prompt pairs |
| `build_caption_vocab.py` | BLIP-2 caption vocabulary for naming |
| `eval_checkpoints.py` | test metrics for saved checkpoints (WGA, per-group, probes) |
| `error_set.py`, `last_layer.py` | JTT/BAM error sets; DFR and AFR baselines |
| `scripts/` | SLURM jobs and summaries; [docs/scripts.md](docs/scripts.md) sorts them |
| `prompts/` | reviewed discovered prompts, control prompts, alternative vocabularies |
| `tests/` | CPU unit tests on synthetic tensors |
| `checkpoints*/`, `results*/`, `logs/` | outputs (not in git) |

Output layout: a run writes `checkpoints_<x>/<run name>/seed_<s>/<timestamp>/`
with `config.json`, `epoch_XX.pt`, `best.pt`, `best_wga.pt`,
`best_pseudo_wga.pt`; `eval_checkpoints.py` appends one CSV row per checkpoint
(`worst_group_acc`, `task_test_acc`, `group_acc_(t,c)`, and for joint concepts
`wga_attr<j>`, the WGA over (class, attribute j)).

## Reproducing the main tables

```bash
PHASE=grid bash scripts/submit_main.sh          # every method, seeds 42 123 456
eval "$(python scripts/summarize_main.py --select)"
PHASE=extend bash scripts/submit_main.sh        # seeds 789 1011 at the chosen values
python scripts/summarize_main.py                # tables
```

The comparison covers ERM, JTT, BAM, GroupDRO on pseudo and true groups, DFR
and AFR (`last_layer.py`) and frozen CLIP probes; true groups appear only in
rows marked as reference. Note: `summarize_main.py` prints the population sd;
the tables above use the sample sd.

## Setup

```bash
uv sync          # uv.lock is the canonical environment; requirements.txt mirrors it for pip
```

Waterbirds is loaded through Hugging Face `datasets`. CelebA is read from
`--celeba_root` / `CELEBA_ROOT` (the directory containing `celeba/`). CLIP,
BLIP-2 and WordNet download on first use.

## Tests

```bash
uv run --locked pytest
```

CPU-only tests for the losses, GroupDRO, the K-fold split, discovery (naming,
filters, clustering) and DFR, on synthetic tensors (no datasets or weights).

## Notes

- CLIP (`openai/clip-vit-base-patch32`) is frozen throughout.
- Images are normalised with ImageNet statistics for the backbone and
  re-normalised on the fly for CLIP (`clip_debias/clip_preprocess.py`).
- AMP is on by default; `--no_amp` turns it off. Training is not bit-for-bit
  deterministic, and CelebA WGA varies by up to about .1 between seeds, so
  compare means over 3+ seeds.
- Test metrics use the true groups; val is used only for checkpoint selection.
