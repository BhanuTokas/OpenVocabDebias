"""
disc.py — The discovery step of DISC (Discover and Cure, Wu et al., ICML 2023)
as a bias-naming baseline, after the official code (github.com/Wuyxin/DISC).

  concept bank   224 concepts x 200 Stable Diffusion images
                 (concept_bank/download.py; categories in CATEGORIES)
  CAVs           a linear SVM (C = 0.1) per concept on the model's penultimate
                 features: its positives vs a few images of every other concept,
                 80% to fit (concept_utils/concept_bank.py, cav_utils.py)
  relevance      conceptual counterfactuals (Abid et al. 2022): the concept
                 weights that move a train image's features to another class
                 (cce_utils.py); per class, exp(mean over the edits that reach
                 it − mean over those that leave it), normalised; the top
                 concepts up to 50% of the mass, at most 20 (filter_concepts.py)
  environments   per class, the features and a correct/wrong bit, UMAP to 2-d
                 and a 3-component Gaussian mixture; environment j joins cluster
                 perm_c(j) of every class (utils/cluster.py, train.py)
  sensitivity    per environment, the gradient of the mean cross-entropy of one
                 batch w.r.t. the linear head; a concept's tendency toward each
                 class softmax(−C·lr·∇W − lr·∇b); its sensitivity for class c the
                 std over environments, normalised over the class's concepts
                 (run_epoch_disc.py, get_cts.py)
Only class labels and the model's predictions are used.  DISC computes the
sensitivity once per training epoch of its own training ("cure"); here it is
computed for the trained ERM over the same number of draws and summed, the
cumulative sensitivity the paper reports (Sec. 4.3), and the top 3 per class
are the names (the paper's "top 3 interpretations").
"""

from __future__ import annotations

import os
from typing import Dict, List, NamedTuple, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# concept_bank/synthetic_concepts/metadata.json of the official code
CATEGORIES: Dict[str, List[str]] = {
    "nature": "bamboo beach bridge bush canopy earth field flower flowerpot "
    "fluorescent forest grass ground harbor hill lake mountain muzzle palm path "
    "plant river sand sea snow tree water".split(),
    "city": "awning base bench building earth fence field ground house manhole "
    "path snow street_s".split(),
    "color": "blackness blueness greenness redness whiteness".split(),
    "texture": "concrete granite leather laminate metal blotchy blurriness stripes "
    "polka_dots knitted cracked frilly waffled scaly lacelike grooved stratified "
    "gauzy marbled flecked stained braided matted meshed cobwebbed spiralled "
    "dotted crosshatched wrinkled woven potholed crystalline paisley veined "
    "fibrous studded bubbly pleated grid perforated porous interlaced smeared "
    "honeycombed sprinkled chequered lined banded bumpy zigzagged swirly pitted "
    "freckled".split(),
    "household": "air_conditioner apron armchair back_pillow balcony bannister "
    "bathroom_s bathtub bed bedclothes bedroom_s cabinet carpet ceiling chair "
    "chandelier chest_of_drawers countertop curtain cushion desk dining_room_s "
    "door door_frame double_door drawer drinking_glass exhaust_hood figurine "
    "fireplace floor flower flowerpot fluorescent ground handle handle_bar "
    "headboard headlight house jar lamp light microwave mirror ottoman oven "
    "pillow plate refrigerator sofa stairs toilet".split(),
    "others": "ashcan airplane bag bus beak bicycle blind board book bookcase "
    "bottle bowl box brick basket bucket bumper can candlestick cap car cardboard "
    "ceramic chain_wheel chimney clock coach coffee_table column computer counter "
    "cup desk engine fabric fan faucet flag floor food footboard frame glass "
    "keyboard lid loudspeaker minibike motorbike napkin pack painted painting pane "
    "paper pedestal person pillar pipe bird cat cow dog horse mouse paw arm back "
    "body ear eye eyebrow female_face leg male_face foot hair hand head inside_arm "
    "knob mouth neck nose outside_arm".split(),
}
# scripts/waterbirds.sh: --concept_categories color-texture-nature.  DISC has no
# CelebA setting; all six categories are used there.
DATASET_CATEGORIES = {
    "waterbirds": ["color", "texture", "nature"],
    "celeba": list(CATEGORIES),
}


def bank_concepts(categories: Sequence[str]) -> List[str]:
    """The concept names of some categories, in order, without repeats."""
    return list(dict.fromkeys(n for c in categories for n in CATEGORIES[c]))


def concept_dirs(root: str, names: Sequence[str]) -> Dict[str, str]:
    """{name: its positives/ folder} for the concepts found under root, either
    root/<name>/positives or one level down (the download unpacks into
    texture/ and non_texture/)."""
    out = {}
    subdirs = [root] + [
        os.path.join(root, d)
        for d in sorted(os.listdir(root))
        if os.path.isdir(os.path.join(root, d))
    ]
    for n in names:
        for d in subdirs:
            p = os.path.join(d, n, "positives")
            if os.path.isdir(p):
                out[n] = p
                break
    return out


def concept_images(folder: str, n: int) -> Tuple[List[str], List[str]]:
    """The first n images of a positives/ folder (sorted) that decode, and the
    ones skipped because they do not (the downloaded bank has truncated
    files; decoding one stops a DataLoader)."""
    from PIL import Image

    good, bad = [], []
    for f in sorted(os.listdir(folder)):
        if len(good) >= n:
            break
        path = os.path.join(folder, f)
        try:
            with Image.open(path) as im:
                im.load()
            good.append(path)
        except Exception:  # truncated, empty or not an image
            bad.append(path)
    return good, bad


# ── CAVs ─────────────────────────────────────────────────────────────────────


class ConceptBank(NamedTuple):
    names: List[str]
    W: torch.Tensor  # (n, d) SVM normals, unnormalised (svm.coef_)
    b: torch.Tensor  # (n,) intercepts
    norm: torch.Tensor  # (n,) |W_i|
    max_margin: torch.Tensor  # (n,) largest train margin (W·x + b) / |W|
    min_margin: torch.Tensor  # (n,) smallest
    pos_mean: torch.Tensor  # (n,) mean train margin of the positives
    neg_mean: torch.Tensor  # (n,) of the negatives

    def to(self, device) -> "ConceptBank":
        return ConceptBank(self.names, *(t.to(device) for t in self[1:]))

    def normalized(self) -> torch.Tensor:
        """max_margin · W / |W| per concept, the step direction of the edits."""
        return self.max_margin[:, None] * self.W / self.norm[:, None]

    def margins(self, x: torch.Tensor) -> torch.Tensor:
        """(N, n) margin of every concept for features x (N, d)."""
        return (x @ self.W.T + self.b) / self.norm


def learn_cavs(
    feats: Dict[str, np.ndarray], c_svm: float = 0.1, seed: int = 0
) -> Tuple[ConceptBank, Dict[str, float]]:
    """A linear SVM per concept: its positives (features of its images) vs
    int(len(pos) // n_concepts) + 1 random images of every other concept,
    80% of each side to fit.  Returns the bank and each CAV's held-out accuracy."""
    from sklearn.svm import SVC

    rng = np.random.default_rng(seed)
    names = list(feats)
    rows, val_acc = [], {}
    for n in names:
        pos = np.asarray(feats[n], dtype=np.float64)
        m = len(pos) // len(names) + 1
        neg = np.concatenate(
            [
                np.asarray(feats[o], dtype=np.float64)[rng.choice(len(feats[o]), m)]
                for o in names
                if o != n
            ]
        )
        # at most as many negatives as positives; with few concepts the rule
        # above gives fewer (with DISC's 84-224 concepts it gives slightly more)
        neg = neg[rng.permutation(len(neg))][: len(pos)]
        p_tr, n_tr = int(0.8 * len(pos)), int(0.8 * len(neg))
        x_tr = np.concatenate([pos[:p_tr], neg[:n_tr]])
        y_tr = np.r_[np.ones(p_tr), np.zeros(n_tr)]
        svm = SVC(C=c_svm, kernel="linear").fit(x_tr, y_tr)
        w, b = svm.coef_[0], float(svm.intercept_[0])
        norm = float(np.linalg.norm(w))
        marg = (x_tr @ w + b) / norm
        x_va = np.concatenate([pos[p_tr:], neg[n_tr:]])
        y_va = np.r_[np.ones(len(pos) - p_tr), np.zeros(len(neg) - n_tr)]
        val_acc[n] = float((svm.predict(x_va) == y_va).mean()) if len(x_va) else 1.0
        rows.append(
            (
                w,
                b,
                norm,
                marg.max(),
                marg.min(),
                marg[y_tr == 1].mean(),
                marg[y_tr == 0].mean(),
            )
        )
    t = lambda i: torch.tensor(
        np.array([r[i] for r in rows]), dtype=torch.float32
    )  # noqa: E731
    bank = ConceptBank(names, t(0), t(1), t(2), t(3), t(4), t(5), t(6))
    return bank, val_acc


# ── Conceptual counterfactuals and relevance ─────────────────────────────────


def counterfactual(
    emb: torch.Tensor,
    target: torch.Tensor,
    bank: ConceptBank,
    head_w: torch.Tensor,
    head_b: torch.Tensor,
    step_size: float = 0.1,
    alpha: float = 0.1,
    beta: float = 1e-2,
    n_steps: int = 100,
    momentum: float = 0.9,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """cce_utils.conceptual_counterfactual for a batch of features emb (B, d),
    each solved on its own (the per-sample losses are summed, so the gradients
    are those of B separate problems): concept weights W (B, n) such that
    emb + W·C reaches `target` under the linear head, with L1 0.1 and L2 0.01
    (both / n), W boxed so no concept's margin leaves its train range, and
    no further increase of a concept already above its positives' mean margin
    (nor decrease below the negatives' mean).  Returns (W, success)."""
    emb = emb.float()
    C = bank.normalized().to(emb)
    n = C.shape[0]
    raw = emb @ bank.W.to(emb).T  # (B, n)
    denom = (bank.max_margin * bank.norm).to(emb)
    b = bank.b.to(emb)
    margins = (raw + b) / bank.norm.to(emb)
    w_max = (bank.max_margin.to(emb) * bank.norm.to(emb) - b - raw) / denom
    w_min = (bank.min_margin.to(emb) * bank.norm.to(emb) - b - raw) / denom
    w_max[margins > bank.pos_mean.to(emb)] = 0.0
    w_min[margins < bank.neg_mean.to(emb)] = 0.0
    w_max, w_min = w_max.clamp_min(0.0), w_min.clamp_max(0.0)
    g = torch.Generator(device="cpu").manual_seed(seed)
    W = torch.nn.Parameter(torch.randn(len(emb), n, generator=g).to(emb))
    opt = torch.optim.SGD([W], lr=step_size, momentum=momentum)
    hw, hb = head_w.float().to(emb), head_b.float().to(emb)
    for _ in range(n_steps):
        opt.zero_grad()
        out = (emb + W @ C) @ hw.T + hb
        loss = (
            F.cross_entropy(out, target, reduction="sum")
            + alpha * (W.abs().sum(1) / n).sum()
            + beta * (W.norm(dim=1) / n).sum()
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            W.data = torch.where(W < w_min, w_min, W)
            W.data = torch.where(W > w_max, w_max, W.data)
    with torch.no_grad():
        success = ((emb + W @ C) @ hw.T + hb).argmax(1) == target
    return W.detach(), success


def topk_mass(prob: torch.Tensor, ratio: float = 0.5, cap: int = 20) -> int:
    """filter_concepts.py's cut on sorted probabilities: up to (not including)
    the first one where the cumulative mass passes ratio, at most cap.  The
    official code keeps none when the first alone passes; one is kept here."""
    over = torch.nonzero(torch.cumsum(prob, 0) > ratio)
    k = int(over[0]) if len(over) else len(prob)
    return max(1, min(k, cap))


def relevant_concepts(
    emb: torch.Tensor,
    y: torch.Tensor,
    bank: ConceptBank,
    head_w: torch.Tensor,
    head_b: torch.Tensor,
    n_classes: int = 2,
    temperature: float = 1.0,
    seed: int = 0,
    **cf_kwargs,
) -> Dict[int, Tuple[List[str], torch.Tensor]]:
    """Per class, the concepts the counterfactuals tie to it, with
    probabilities (filter_concepts.filter_relevant_concepts).  A correctly
    classified image of class y is edited toward every other class c: a success
    counts for c ("pos") and against y ("neg"); a misclassified one is edited
    back to y, a success counting for y."""
    y = y.long()
    pred = (emb.float() @ head_w.float().T + head_b.float()).argmax(1)
    pos = {c: [] for c in range(n_classes)}
    neg = {c: [] for c in range(n_classes)}
    for c in range(n_classes):  # correct images of another class, edited to c
        m = (pred == y) & (y != c)
        if m.any():
            W, ok = counterfactual(
                emb[m],
                torch.full((int(m.sum()),), c, device=emb.device),
                bank,
                head_w,
                head_b,
                seed=seed + c,
                **cf_kwargs,
            )
            pos[c].append(W[ok])
            for k in range(n_classes):
                neg[k].append(W[ok & (y[m] == k)])
    m = pred != y  # misclassified images, edited back to their class
    if m.any():
        W, ok = counterfactual(
            emb[m], y[m], bank, head_w, head_b, seed=seed + n_classes, **cf_kwargs
        )
        for k in range(n_classes):
            pos[k].append(W[ok & (y[m] == k)])
    out = {}
    for c in range(n_classes):
        p, q = torch.cat(pos[c]) if pos[c] else None, (
            torch.cat(neg[c]) if neg[c] else None
        )
        sim_pos = p.mean(0) if p is not None and len(p) else torch.ones(len(bank.names))
        sim_neg = (
            q.mean(0) if q is not None and len(q) else torch.zeros(len(bank.names))
        )
        sim = torch.exp((sim_pos - sim_neg) / temperature)
        prob = sim / sim.sum()
        order = prob.argsort(descending=True)
        k = topk_mass(prob[order])
        out[c] = ([bank.names[i] for i in order[:k]], prob[order[:k]])
    return out


# ── Environments and sensitivity ─────────────────────────────────────────────


def cluster_classes(
    emb: np.ndarray,
    y: np.ndarray,
    correct: np.ndarray,
    n_clusters: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """Per class, a cluster id for each sample: UMAP (2-d, 10 neighbours,
    min_dist 0) of the features with a correct/wrong column, then a Gaussian
    mixture of n_clusters components (DISC's default 'gmm')."""
    import umap
    from sklearn.mixture import GaussianMixture

    out = np.zeros(len(y), dtype=int)
    for c in np.unique(y):
        m = y == c
        reps = np.concatenate([emb[m], correct[m, None].astype(float)], axis=1)
        low = umap.UMAP(
            n_components=2, n_neighbors=10, min_dist=0.0, random_state=seed
        ).fit_transform(reps)
        out[m] = GaussianMixture(n_clusters, random_state=seed).fit(low).predict(low)
    return out


def environments(
    y: np.ndarray, cluster: np.ndarray, perm: Dict[int, np.ndarray]
) -> List[np.ndarray]:
    """Environment j: the samples of cluster perm[c][j] of every class c."""
    n_env = len(next(iter(perm.values())))
    return [
        np.flatnonzero(
            np.any([(y == c) & (cluster == perm[c][j]) for c in perm], axis=0)
        )
        for j in range(n_env)
    ]


def concept_tendency(
    bank: ConceptBank,
    emb: torch.Tensor,
    y: torch.Tensor,
    head_w: torch.Tensor,
    head_b: torch.Tensor,
    lr: float,
) -> torch.Tensor:
    """(n, C) softmax(−(C·lr·∇Wᵀ + lr·∇b)) for one batch: how a head step on its
    mean cross-entropy moves each concept toward each class (get_cts.py)."""
    w = head_w.detach().float().clone().requires_grad_(True)
    b = head_b.detach().float().clone().requires_grad_(True)
    loss = F.cross_entropy(emb.float() @ w.T + b, y.long())
    gw, gb = torch.autograd.grad(loss, [w, b])
    scores = bank.normalized() @ (lr * gw.T) + lr * gb
    return torch.softmax(-scores, dim=1)


def class_sensitivity(
    probs: Sequence[torch.Tensor], c: int, idx: Sequence[int]
) -> torch.Tensor:
    """For class c's concepts idx: the std over environments of their tendency
    toward c, normalised to sum 1 (run_epoch_disc.py)."""
    p = torch.stack([pr[list(idx), c] for pr in probs])  # (envs, concepts)
    s = p.std(0)
    return s / s.sum() if s.sum() > 0 else torch.full_like(s, 1.0 / len(s))
