#!/usr/bin/env python
"""
samyna_discover.py — "Say My Name" (SaMyNa, Ciranni et al., arXiv 2408.09570)
discovery on an ERM run that kept its epoch checkpoints.

Steps and settings are the paper's (clip_debias/samyna.py): the epoch t* with
the most confidently wrong train errors, k = 10 medoids of each class's correct
train samples and its 10 most confident errors, LLaVA-NeXT 34B captions with the
paper's prompt, keywords in at least 15% of a class's captions, scored against
the class's caption embedding (MiniLM) and kept above 0.2.  Only class labels
and the model's predictions are used.  The ERM is the repo's (ResNet-18, AdamW;
the paper trains its own with SGD), as for the other discovery baselines.

Three prompt files (clip_debias/naming.py), all "accept": true:
  auto     the keywords as found, waterbird (class 1) vs landbird (class 0)
           keywords.  No one chooses anything
  wordnet  auto after DOVE's class-word filter (WordNet, --target_words)
  paper    the keywords the paper reports for the dataset (App. G)

Usage
-----
    python samyna_discover.py <ERM run dir with epoch_XX.pt> --target_words bird \\
        --out_dir results_samyna/wb_resnet18
Outputs in --out_dir: captions.jsonl, keywords.json, prompts_<variant>.json.
"""

import argparse
import glob
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.transforms.functional import to_pil_image

from build_caption_vocab import MEAN, STD
from clip_debias import naming, samyna
from clip_debias.clip_oracle import CLIPOracle
from clip_debias.data import build_dataloaders
from clip_debias.naming import bias_splits, drop_target, write_variants
from clip_debias.waterbirds_data import build_waterbirds_dataloaders
from error_set import train_eval_dataset
from eval_checkpoints import load_run_cfg


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run_dir", help="ERM run directory with config.json and epoch_XX.pt")
    p.add_argument("--celeba_root", default=None)
    p.add_argument("--target_words", nargs="+", required=True, help="class names")
    p.add_argument("--k", type=int, default=samyna.K)
    p.add_argument("--f_min", type=float, default=samyna.F_MIN)
    p.add_argument("--t_sim", type=float, default=samyna.T_SIM)
    p.add_argument("--captioner", default=samyna.CAPTIONER)
    p.add_argument("--no_8bit", action="store_true", help="captioner in fp16")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--caption_batch", type=int, default=5)
    p.add_argument("--text_encoder", default=samyna.TEXT_ENCODER)
    p.add_argument(
        "--captions",
        default=None,
        help="reuse captions instead of running the captioner: a captions.jsonl "
        "(this script's, or any with idx and caption per line) holding every "
        "selected train index",
    )
    p.add_argument(
        "--clip_cache",
        default=None,
        help="train CLIP embeddings (checkpoints_schemes/<tag>/clip_train.pt): also "
        "report how well each pair labels the true bias on train",
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=0, help="k-medoids start")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--no_amp", action="store_true")
    return p.parse_args()


def predict(cfg, ckpt, ds, args):
    probs, feats, _ = naming.predict(
        cfg, ckpt, ds, args.batch_size, args.num_workers, not args.no_amp
    )
    return probs, feats


def main():
    args = parse_args()
    cfg, dataset, _ = load_run_cfg(
        args.run_dir, SimpleNamespace(**vars(args), dataset="auto")
    )
    ds = train_eval_dataset(cfg, dataset)
    y = np.array(naming.ds_labels(ds))
    epochs = sorted(glob.glob(os.path.join(args.run_dir, "epoch_*.pt")))
    if not epochs:
        raise SystemExit(f"no epoch_XX.pt in {args.run_dir}: SaMyNa picks the epoch")

    # 3.1: the epoch with the most confidently wrong train errors
    margins = []
    for f in epochs:
        probs, _ = predict(cfg, f, ds, args)
        margins.append(samyna.misclassification_margin(probs, y))
        print(
            f"  {os.path.basename(f)}: train error {(margins[-1] > 0).mean():.3f}, "
            f"mean margin of the errors {margins[-1][margins[-1] > 0].mean():.3f}"
            if (margins[-1] > 0).any()
            else f"  {os.path.basename(f)}: no train errors"
        )
    t, means = samyna.select_epoch(margins)
    ckpt = epochs[t]
    print(f"  t* = {os.path.basename(ckpt)}")

    # 3.2.1: medoids of the correct, most confident errors, per learned class
    probs, feats = predict(cfg, ckpt, ds, args)
    pred, margin = probs.argmax(1), samyna.misclassification_margin(probs, y)
    picked = samyna.select_samples(feats, y, pred, margin, args.k, args.seed)
    rows = []
    for c, (correct, wrong) in picked.items():
        print(f"  class {c}: {len(correct)} medoids, {len(wrong)} errors predicted {c}")
        rows += [(int(i), c, "correct") for i in correct]
        rows += [(int(i), c, "misclassified_as") for i in wrong]

    # 3.2.2: captions
    if args.captions:
        with open(args.captions, encoding="utf-8") as f:
            known = {int(r["idx"]): r["caption"] for r in map(json.loads, f)}
        missing = [i for i, _, _ in rows if i not in known]
        if missing:
            raise SystemExit(f"{args.captions} has no caption for train {missing[:10]}")
        caps = [known[i] for i, _, _ in rows]
    else:
        pil = [to_pil_image((ds[i][0] * STD + MEAN).clamp(0, 1)) for i, _, _ in rows]
        caps = samyna.caption_llava(
            pil,
            args.captioner,
            not args.no_8bit,
            args.max_new_tokens,
            args.caption_batch,
        )
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "captions.jsonl"), "w", encoding="utf-8") as f:
        for (i, c, role), cap in zip(rows, caps):
            f.write(
                json.dumps(
                    dict(
                        idx=i,
                        y=int(y[i]),
                        pred=int(pred[i]),
                        learned_class=c,
                        role=role,
                        caption=cap,
                    )
                )
                + "\n"
            )

    # 3.2.3-3.2.5: keywords, class embeddings, scores
    by_class = {
        c: [cap for (_, cc, _), cap in zip(rows, caps) if cc == c] for c in picked
    }
    tokenize, stop = samyna.nltk_tokenizer()
    pool = samyna.keyword_pool(by_class, tokenize, stop, args.f_min)
    print(f"  keyword pool ({len(pool)}): {pool}")
    enc = samyna.SentenceEncoder(args.text_encoder, cfg.device)
    cap_emb = enc(caps)
    e = {}
    for c in picked:
        mine = [j for j, (_, cc, _) in enumerate(rows) if cc == c]
        ok = torch.tensor([rows[j][2] == "correct" for j in mine], dtype=torch.bool)
        ec = cap_emb[mine]
        e[c] = samyna.class_embedding(ec[ok], ec[~ok])
    found = samyna.score_keywords(pool, enc(pool), samyna.center_classes(e), args.t_sim)
    for c, kw in found.items():
        print(f"  learned class {c}: " + ", ".join(f"{w} ({s:.3f})" for w, s in kw))

    names = {c: [w for w, _ in kw] for c, kw in found.items()}
    paper = samyna.PAPER_KEYWORDS[dataset]
    variants = {
        "auto": (names.get(1, []), names.get(0, [])),
        "wordnet": (
            drop_target(names.get(1, []), args.target_words),
            drop_target(names.get(0, []), args.target_words),
        ),
        "paper": (paper[1], paper[0]),
    }
    oracle = CLIPOracle(cfg.clip_model, device=cfg.device)
    build = (
        build_waterbirds_dataloaders if dataset == "waterbirds" else build_dataloaders
    )
    splits = bias_splits(
        oracle, build(cfg)[1].dataset, args.clip_cache, args.num_workers
    )
    meta = dict(run_dir=args.run_dir, ckpt=os.path.basename(ckpt), split="train")
    report = write_variants("samyna", variants, args.out_dir, oracle, splits, meta)
    with open(os.path.join(args.out_dir, "keywords.json"), "w") as f:
        json.dump(
            dict(
                captioner=args.captioner,
                load_in_8bit=not args.no_8bit,
                text_encoder=args.text_encoder,
                k=args.k,
                f_min=args.f_min,
                t_sim=args.t_sim,
                epoch=os.path.basename(ckpt),
                epoch_margins={os.path.basename(f): m for f, m in zip(epochs, means)},
                pool=pool,
                scores={str(c): kw for c, kw in found.items()},
                variants=report,
            ),
            f,
            indent=1,
        )
    print(f"\n  written to {args.out_dir}")


if __name__ == "__main__":
    main()
