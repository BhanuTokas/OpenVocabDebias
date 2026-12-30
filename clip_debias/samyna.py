"""
samyna.py — "Say My Name" (SaMyNa, Ciranni et al., arXiv 2408.09570) as a
bias-naming baseline.  Section and equation numbers are the paper's.

  3.1  The biased model's epoch t* with the most confidently wrong train
       errors: d_{t,n} = max(ŷ) − ŷ(y_n) for a misclassified sample, else 0
       (Eq. 1); t* = argmax_t mean of d_t over the misclassified (Eq. 2).
  3.2.1 Per learned class c, k medoids of the train samples correctly classified
       as c (k-medoids in the model's latent space) and the k samples
       misclassified *as* c with the largest d_{t*}.
  3.2.2 Captions of those 2·k·C images by a multimodal LLM (LLaVA-NeXT 34B,
       8-bit) with the paper's prompt.
  3.2.3 Keywords: lower-case, NLTK word tokens, no stop words; a word stays if
       it is in at least f_min of a class's captions.
  3.2.4 Class embedding E(c): the mean over (correct, misclassified) caption
       pairs of their averaged embeddings (Eq. 3), minus the mean over classes
       (Eq. 4); sentence embeddings from paraphrase-MiniLM-L12-v2.
  3.2.5 Keyword score s(ψ, c) = cos(ψ, E*(c)) (Eq. 5), kept above t_sim and
       ranked.
Only class labels and the model's predictions are used, no group labels.
Settings (Sec. 4.1): k 10, f_min 0.15, t_sim 0.2.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PROMPT = (
    "Describe this image in detail. Pay particular attention to the subject and "
    "where they are. Describe as many details as possible"
)
CAPTIONER = "llava-hf/llava-v1.6-34b-hf"
TEXT_ENCODER = "sentence-transformers/paraphrase-MiniLM-L12-v2"
K, F_MIN, T_SIM = 10, 0.15, 0.2

# The keywords the paper reports (App. G, Tables 21-22), per learned class,
# best first: the published discovery output.
PAPER_KEYWORDS: Dict[str, Dict[int, List[str]]] = {
    "waterbirds": {
        0: ["forest", "foliage", "tree", "stalks", "branch", "trees", "branches"]
        + ["vegetation"],
        1: ["ocean", "beach", "shore", "water", "waves", "boat", "river", "lake"]
        + ["flying"],
    },
    "celeba": {
        0: ["man", "male"],
        1: ["woman", "blonde", "mascara", "makeup", "lipstick", "eyeliner"],
    },
}


# ── 3.1  Which epoch ─────────────────────────────────────────────────────────


def misclassification_margin(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Eq. 1: d_n = max(ŷ_n) − ŷ_n(y_n) where argmax ŷ_n ≠ y_n, else 0."""
    probs, y = np.asarray(probs), np.asarray(y)
    wrong = probs.argmax(1) != y
    d = probs.max(1) - probs[np.arange(len(y)), y]
    return np.where(wrong, d, 0.0)


def select_epoch(margins: Sequence[np.ndarray]) -> Tuple[int, List[float]]:
    """Eq. 2: the index t of the epoch whose misclassified samples have the
    largest mean margin, and that mean for every epoch (0 with no errors)."""
    means = []
    for d in margins:
        d = np.asarray(d)
        n_wrong = int((d > 0).sum())
        means.append(float(d.sum() / n_wrong) if n_wrong else 0.0)
    return int(np.argmax(means)), means


# ── 3.2.1  Which samples ─────────────────────────────────────────────────────


def k_medoids(
    x: np.ndarray, k: int, seed: int = 0, max_points: int = 4000, n_iter: int = 50
) -> np.ndarray:
    """Indices into x of k medoids (Euclidean), by alternating assignment and
    medoid update from a k-means++ start.  Above max_points samples a seeded
    subset is clustered (the full distance matrix of a CelebA class does not
    fit in memory).  Fewer than k points: all of them."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n <= k:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(n, max_points, replace=False)) if n > max_points else None
    xs = x if sub is None else x[sub]
    # |a|² + |b|² − 2a·b: only the (n, n) matrix, not the (n, n, d) differences
    # (65 GB for 4000 CelebA features, which ran out of memory)
    sq = (xs**2).sum(1)
    dist = np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2.0 * xs @ xs.T, 0.0, None))
    med = [int(rng.integers(len(xs)))]
    for _ in range(1, k):  # k-means++ seeding on the distances
        d2 = dist[:, med].min(1) ** 2
        med.append(int(rng.choice(len(xs), p=d2 / d2.sum())))
    med = np.array(med)
    for _ in range(n_iter):
        assign = dist[:, med].argmin(1)
        new = med.copy()
        for j in range(k):
            members = np.flatnonzero(assign == j)
            if len(members):
                new[j] = members[dist[np.ix_(members, members)].sum(1).argmin()]
        if np.array_equal(new, med):
            break
        med = new
    return med if sub is None else sub[med]


def select_samples(
    feats: np.ndarray,
    y: np.ndarray,
    pred: np.ndarray,
    margin: np.ndarray,
    k: int = K,
    seed: int = 0,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Per learned class c: (S_correct(c), S_misclass(c)) as dataset indices —
    k medoids of the samples of class c predicted c, and the k samples
    predicted c but of another class with the largest margin."""
    y, pred, margin = np.asarray(y), np.asarray(pred), np.asarray(margin)
    out = {}
    for c in np.unique(y):
        correct = np.flatnonzero((y == c) & (pred == c))
        wrong = np.flatnonzero((pred == c) & (y != c))
        med = correct[k_medoids(feats[correct], k, seed)] if len(correct) else correct
        top = wrong[np.argsort(-margin[wrong], kind="stable")[:k]]
        out[int(c)] = (med, top)
    return out


# ── 3.2.3  Keywords ──────────────────────────────────────────────────────────


def nltk_tokenizer() -> Tuple[Callable[[str], List[str]], set]:
    """NLTK word tokenizer and English stop words (downloaded on first use)."""
    import nltk

    for res, path in (
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
    ):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(res, quiet=True)
    from nltk.corpus import stopwords

    return nltk.word_tokenize, set(stopwords.words("english"))


def caption_words(caption: str, tokenize: Callable, stop: set) -> set:
    """The distinct words of a caption: lower-case word tokens, no stop words and
    no punctuation or numbers (tokens without a letter)."""
    return {
        w
        for w in tokenize(caption.lower())
        if w not in stop and any(ch.isalpha() for ch in w)
    }


def keyword_pool(
    captions: Dict[int, List[str]], tokenize: Callable, stop: set, f_min: float = F_MIN
) -> List[str]:
    """Ψ: words in at least f_min of the captions of some class c (f_w(c) counts
    the captions of c holding w), in order of their largest such fraction."""
    best: Dict[str, float] = {}
    for c, caps in captions.items():
        if not caps:
            continue
        counts = Counter(w for cap in caps for w in caption_words(cap, tokenize, stop))
        for w, n in counts.items():
            best[w] = max(best.get(w, 0.0), n / len(caps))
    keep = [w for w, f in best.items() if f >= f_min]
    return sorted(keep, key=lambda w: (-best[w], w))


# ── 3.2.4-3.2.5  Class embeddings and scores ─────────────────────────────────


def class_embedding(correct: torch.Tensor, misclass: torch.Tensor) -> torch.Tensor:
    """Eq. 3: the mean over all (i, j) pairs of (E_i^correct + E_j^misclass) / 2,
    which is the average of the two means.  With no sample misclassified as
    the class, the correct samples' mean alone."""
    if len(misclass) == 0:
        return correct.float().mean(0)
    if len(correct) == 0:
        return misclass.float().mean(0)
    return (correct.float().mean(0) + misclass.float().mean(0)) / 2


def center_classes(e: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
    """Eq. 4: E*(c) = E(c) − mean over classes of E(i)."""
    mean = torch.stack(list(e.values())).mean(0)
    return {c: v - mean for c, v in e.items()}


def score_keywords(
    words: List[str],
    word_emb: torch.Tensor,
    e_star: Dict[int, torch.Tensor],
    t_sim: float = T_SIM,
) -> Dict[int, List[Tuple[str, float]]]:
    """Eq. 5: per class, the keywords with cos(ψ, E*(c)) above t_sim, best first."""
    out = {}
    for c, e in e_star.items():
        s = F.cosine_similarity(word_emb.float(), e.float()[None], dim=-1)
        ranked = sorted(zip(words, s.tolist()), key=lambda t: -t[1])
        out[c] = [(w, round(v, 4)) for w, v in ranked if v > t_sim]
    return out


# ── Models ───────────────────────────────────────────────────────────────────


class SentenceEncoder:
    """paraphrase-MiniLM-L12-v2 as sentence-transformers runs it: the
    transformer's token states, mean-pooled over the attention mask, inputs
    cut at 128 tokens, no normalisation."""

    def __init__(self, name: str = TEXT_ENCODER, device: str = "cuda"):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, texts: List[str], batch_size: int = 64) -> torch.Tensor:
        out = []
        for s in range(0, len(texts), batch_size):
            b = self.tok(
                texts[s : s + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            h = self.model(**b).last_hidden_state
            m = b["attention_mask"][..., None].float()
            out.append(((h * m).sum(1) / m.sum(1).clamp_min(1e-9)).cpu())
        return torch.cat(out) if out else torch.zeros(0, 384)


@torch.no_grad()
def caption_llava(
    images,
    name: str = CAPTIONER,
    load_in_8bit: bool = True,
    max_new_tokens: int = 512,
    batch_size: int = 5,
) -> List[str]:
    """Captions of PIL images by LLaVA-NeXT with the paper's prompt, greedy
    decoding (the paper states no generation settings)."""
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        LlavaNextForConditionalGeneration,
    )

    processor = AutoProcessor.from_pretrained(name)
    processor.tokenizer.padding_side = "left"
    kw = dict(device_map="auto", torch_dtype=torch.float16)
    if load_in_8bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = LlavaNextForConditionalGeneration.from_pretrained(name, **kw).eval()
    conv = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
        }
    ]
    text = processor.apply_chat_template(conv, add_generation_prompt=True)
    out = []
    for s in range(0, len(images), batch_size):
        imgs = images[s : s + batch_size]
        b = processor(
            images=imgs, text=[text] * len(imgs), return_tensors="pt", padding=True
        ).to(model.device)
        ids = model.generate(**b, max_new_tokens=max_new_tokens, do_sample=False)
        new = ids[:, b["input_ids"].shape[1] :]
        out += [
            c.strip() for c in processor.batch_decode(new, skip_special_tokens=True)
        ]
        print(f"  captioned {len(out)} / {len(images)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return out
