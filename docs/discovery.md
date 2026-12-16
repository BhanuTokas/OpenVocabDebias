# Automatic bias discovery

How `discover_biases.py` finds and names a bias, which settings to use, and the
experiments behind each choice. All numbers: worst-group accuracy (WGA) on test
at the label-free checkpoint `best_pseudo_wga.pt`, ResNet-18, mean ± sample sd
over seeds 42 123 456, unless noted. Waterbirds (WB) WGA is over the 4 (bird ×
place) groups; CelebA (target Blond_Hair) over the 4 (Blond × Male) groups
unless "8 groups" (× Young) is said.

## Recommended settings

| Step | Setting | Flag / script variable |
|---|---|---|
| Errors | main ERM run's `epoch_01.pt`, train split | `--split train --ckpt epoch_01.pt` |
| Nothing pre-removed | no hand-written concept | `--prompted none` |
| Directions | one per class: mean(errors) − mean(correct) in CLIP space | `--clusters 1` (default) |
| Vocabulary | BLIP-2 captions of train images | `--vocab_file results_captions/<tag>/vocab.txt` |
| Target filter | class names + WordNet kinds/parts | `--target_words <class names> --target_expand wordnet` |
| Naming | correlation of phrase zero-shot scores with the direction | `--naming corr` (default) |
| Which pair to use | the class with the most errors | `--accept_most_errors` |
| Training | whitened decorrelation λ 10 + pseudo-group reweighting | `scripts/train_confirmed.sh` |
| CelebA | nothing hand-prompted | `CELEBA_PROMPTED=none` |

`scripts/auto_debias.sh` runs exactly this; `scripts/caption_prompts.sh` is the
discovery step on its own (`FILTER`, `VOCAB_SRC`, `NAMING` switch the
variants).

## The pipeline in detail

### 1. Errors

The main ERM run's `epoch_01.pt` predicts every train image without
augmentation. After one epoch a pretrained ResNet has not memorised train, so
its train errors still show the shortcut; val is kept for checkpoint selection
only. Held-out alternatives (K-fold cross-fitting, bootstraps:
`scripts/discovery_cf.sh`, `scripts/discovery_schemes.sh`) gave directions
close to this one (on WB |cos| .88 with the 5-fold cross-fit direction) and no
better prompts.

### 2. Directions

`clip_debias/discovery.py: cluster_error_directions`. Per class, the unit
vector `mean(v of errors) − mean(v of correct)` over CLIP image embeddings `v`.
`--clusters K` splits the errors by k-means (k by silhouette) into several
directions; the correct side is always one mean. Extra clusters did not help on
WB, and on CelebA picking a cluster by size picks the hair-colour (target)
cluster, so the default is one direction per class.

### 3. Target filter

Captions name the class freely ("a pelican", "blonde woman"), and those phrases
would name the target, not the bias. `--target_words` drops every phrase with a
word starting with a class word; `--target_expand wordnet`
(`wordnet_target_words`) adds the vocabulary words WordNet relates to a class
name, in any noun sense:

- synonyms (the root's own synsets): bird; blond, blonde; hair
- kinds of it (hypernym chain reaches the root): pelican, duck, loon, seagull;
  beard, mustache, fur, bangs, braid, ponytail
- parts of it (part/member/substance meronyms, transitively): beak, wings;
  hairline

Not dropped: more general words (animal, person), wholes (flock), siblings,
kinds of parts ("down" for feather), adjectives. On our captions it removed 9
words on WB and 16 on CelebA. Side effect: beard and mustache (kinds of hair)
are dropped on CelebA although they are gender cues; gender was still found.

`--target_filter` (a partial-correlation rule) also drops phrases that follow
the class more than the direction. Do not use it on WB: place agrees with the
class 95% of the time, so it dropped forest, trees, water (WGA .785).

### 4. Naming

`name_scores`: each phrase's CLIP zero-shot score over all train images is
correlated with the direction's score; the 5 most positive and 5 most negative
phrases form the pair. `--naming cosine` instead ranks phrases by the cosine of
their text embedding with the direction (retrieval, as in DrawTheName); it
produces similar-looking names but labels the bias worse (worst cell .625 vs
.750 on WB) and trains worse on both datasets.

### 5. Which pair

Each class gives a pair. `--accept_most_errors` accepts the one with the most
errors behind it (CelebA: not-blond, 5617 vs 2216 errors; WB: waterbird, 113 vs
19). `--accept_class K` fixes a class instead. The output JSON keeps every
pair, so a person can still review it.

### 6. Training

`scripts/train_confirmed.sh PROMPTS=<file>`: the accepted pair defines the
concept for whitened decorrelation (λ 10) and the zero-shot pseudo-groups for
reweighting and checkpoint selection. On WB nothing else is prompted; on CelebA
set `CELEBA_PROMPTED=none` (the script's default still adds hand-written Young
prompts, an older experiment).

## Results behind the defaults

Vocabulary and filter (class 0 accepted on WB, before the most-errors rule):

| WB variant | WGA |
|---|---|
| built-in list, reviewed by hand | .835 ± .017 |
| captions, hand-picked word filter | .832 ± .035 |
| captions, WordNet filter | .823 ± .018 |
| captions, partial-correlation filter | .785 ± .011 |

Fully automatic (most-errors class, nothing reviewed):

| Variant | WB | CelebA 4 groups | CelebA 8 groups | CelebA overall acc |
|---|---|---|---|---|
| hand-written prompts (main tables) | .852 ± .032 | .875 ± .017 | .791 ± .016 | .915 |
| **captions + WordNet, correlation naming**, first run | **.835 ± .035** | **.889 ± .010** | **.795 ± .029** | .905 |
| the same, second run (same pair) | .825 ± .027 | .860 ± .037 | | .921 |
| the same, both runs | .830 ± .028 | .874 ± .029 | .794 ± .033 | |
| built-in list + WordNet | .829 ± .022 | | | |
| captions + WordNet, cosine naming | .800 ± .030 | .843 ± .031 | .778 ± .070 | .925 |
| direction only, no words (`DIR_CONCEPTS`) | .734 ± .011 | .830 ± .059 | .716 ± .084 | .923 |
| hybrid: direction for decorrelation, names for groups (WB class 0) | .830 ± .031 | | | |

The discovered pairs: WB "forest, tree branch, plants, branch, green plants |
ocean, beach, shore, boat, island" (labels true place at .882 balanced
accuracy); CelebA "handsome man, young man, man, boy, tie posing | actress,
beautiful woman, woman, gold dress, red heart" (.978 for gender).

### Why words beat the raw direction

On WB the most-errors direction (waterbird class) correlates with place (−.82)
and almost as much with the class itself (−.81). Most of that class's 113
errors are not background errors: 81% are waterbirds on water (97% among the
correct ones), so the direction mixes background and bird appearance. Within the
class it correlates with place at −.35, against −.49 for the named pair, and
92% of its length remains after the pair is projected out
(`scripts/error_geometry.py`; the errors form no clear clusters). Cutting its score in two gives
poor pseudo-groups (worst cell .511), and training on it gives .734. The named
pair keeps only the background, because the WordNet filter removed every bird
word, and trains to .830 (both runs). The worst-cell accuracy of a pair or a direction as a
labeller of the true bias, printed by discovery with `--report_truth`,
predicted the order of the trained runs in every comparison.

### What did not work

- **A second bias by a second round** (`scripts/celeba_rounds.sh`,
  `scripts/discover_round2.sh`): with the gender pair removed, the next
  direction on CelebA was gender again or noise, not age; two-round training
  scored below one round (8 groups .661–.710). A blond-class k-means cluster
  with Young correlation +.30 does appear once gender is removed, but it is
  small and its names are mostly noise.
- **Adding hand-written Young prompts** to the discovered gender pair lowered
  4-group WGA (.830 vs .874 over both runs), within seed noise.

## Analysis tools

- `--report_truth`: correlation of each direction with the true attributes,
  and the pair's labelling accuracy (`prompt_bal`, `prompt_worst`) and the
  direction's (`dir_bal`, `dir_worst`). Uses true labels for analysis only.
- `scripts/error_geometry.py`: 2-D PCA / t-SNE of one class's correct vs
  misclassified train images, before and after projecting out the named pair,
  with k-means group mix and a coordinates CSV (CPU is enough).
- `scripts/eval_8group.sh`: scores any finished CelebA run over the 8
  (Blond, Male, Young) groups.
- `scripts/compare_discovery.py`: agreement between discovery outputs.

## Caveats

- Three seeds cannot resolve CelebA differences below about .05–.1: the same
  configuration varies by up to .13 between seeds, and AMP training is not
  deterministic.
- The vocabulary and the ERM run come from seed 42 and are reused for all
  training seeds.
- Discovery needs the class names (for the WordNet filter); everything else is
  automatic.
