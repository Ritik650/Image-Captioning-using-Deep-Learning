"""Evaluate a trained captioner (or the retrieval baseline) on ROCO validation / test.

Examples
    # beam search only
    python src/evaluate.py --run runs/clip_l14 --split test --beam 3 --alpha 1.0
    # beam search + nearest-neighbour consensus reranking of the n-best list
    python src/evaluate.py --run runs/clip_l14 --split test --beam 5 --n_best 5 --rerank --k 30 --lam 0.02
    # pure retrieval baseline (no decoder)
    python src/evaluate.py --retrieval --split test --k 30
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import Grid, Vocab, load_split, run_features, amp_dtype  # noqa: E402
from metrics import coco_metrics, fmt  # noqa: E402
from model import load_model  # noqa: E402
from retrieval import Consensus, RetrievalContext, knn  # noqa: E402


def decode_nbest(run, split, beam, alpha, min_len, no_repeat, n_best, bs=128, cache=True, data_dir="data/roco"):
    """Return list (per image) of [(caption, normalised_logprob), ...]; cached on disk.
    Uses the features / neighbours the run was trained with (its args.json)."""
    run = Path(run)
    tag = f"nbest_{split}_b{beam}_a{alpha}_m{min_len}_nr{no_repeat}_n{n_best}.json"
    if cache and (run / tag).exists():
        return json.loads((run / tag).read_text())
    model, _ = load_model(run / "best.pt")
    vocab = Vocab.load(run / "vocab.json")
    feats_dirs, nn_dir = run_features(run)
    feats = Grid(feats_dirs, split)
    ctx = None
    if model.n_ret:
        train_caps = load_split(data_dir, "train")["norm"].tolist()
        ctx = RetrievalContext(vocab, train_caps, nn_dir, model.n_ret, model.cfg["ret_len"])
    out = []
    for i in range(0, len(feats), bs):
        ret = ctx.get(split, torch.arange(i, min(i + bs, len(feats)))).cuda() if ctx else None
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype()):
            hyps = model.beam_search(feats[i:i + bs].cuda(), ret=ret, beam=beam, alpha=alpha, min_len=min_len,
                                     no_repeat=no_repeat, n_best=n_best)
        out += [[(vocab.decode(t), s) for t, s in h] for h in hyps]
    if cache:
        (run / tag).write_text(json.dumps(out))
    return out


def pool_nbest(*lists):
    """Union of several n-best lists (per image), keeping the best score of duplicate captions."""
    out = []
    for per_q in zip(*lists):
        d = {}
        for hyps in per_q:
            for c, s in hyps:
                d[c] = max(d.get(c, -1e9), s)
        out.append(list(d.items()))
    return out


def rerank(nbest, sims, idxs, cons, lam, temp, train_caps=None, n_nn_cands=0, self_w=0.0):
    """Pick, per image, the candidate with the highest neighbour consensus (+ lam * model score).

    Candidates are the decoder n-best list, optionally plus the captions of the first n_nn_cands
    nearest training neighbours. score(c) = sum_j w_j * sim(c, caption_j), with w = softmax of the
    image similarities / temp. A retrieved caption's similarity to its OWN entry is replaced by
    self_w: 0 = pure consensus (Devlin et al. 2015), 1 = full credit (favours copying the caption
    of a very similar training image).
    """
    cands, scores, srcs = [], [], []
    for q, hyps in enumerate(nbest):
        c = [h[0] for h in hyps]
        s = [h[1] for h in hyps]
        src = [-1] * len(c)
        for j in range(n_nn_cands):
            cap = train_caps[idxs[q][j]]
            if cap not in c:
                c.append(cap)
                s.append(min(s) if s else 0.0)  # no model score for retrieved captions: be conservative
                src.append(j)
        cands.append(c)
        scores.append(np.array(s))
        srcs.append(src)
    flat = [c for cs in cands for c in cs]
    M = cons.embed(flat)  # one TF-IDF transform for all candidates
    W = cons.weights(sims, temp)
    preds, row = [], 0
    for q, cs in enumerate(cands):
        n = len(cs)
        C = (M[row:row + n] @ cons.train_mat[idxs[q]].T).toarray()
        row += n
        for i, j in enumerate(srcs[q]):
            if j >= 0:
                C[i, j] = self_w
        preds.append(cs[int(np.argmax(C @ W[q] + lam * scores[q]))])
    return preds


def run_system(cfg, split, data_dir="data/roco", knn_device=None, train_caps=None, cons=None):
    """Full system described by a config (see configs/consensus_rerank.json): pool the n-best lists of every
    (run, beam, alpha), add the captions of the nearest training images, pick by consensus.
    Returns (predictions, fraction of predictions that are retrieved training captions)."""
    feats_dir = Path(cfg["feats"])
    if train_caps is None:
        train_caps = load_split(data_dir, "train")["norm"].tolist()
    cons = cons or Consensus(train_caps)
    lists = [decode_nbest(r, split, b, a, 1, cfg["no_repeat"], cfg["n_best"], data_dir=data_dir)
             for r in cfg["runs"] for b, a in cfg["decodes"]]
    pooled = pool_nbest(*lists) if lists else [[] for _ in range(len(np.load(feats_dir / f"{split}_emb.npy")))]
    if not cfg.get("rerank", True):  # plain beam search: top hypothesis of the first list
        return [h[0][0] for h in lists[0]], 0.0
    sims, idxs = knn(np.load(feats_dir / f"{split}_emb.npy"), np.load(feats_dir / "train_emb.npy"), cfg["k"],
                     exclude_self=(split == "train"), device=knn_device)
    preds = rerank(pooled, sims, idxs, cons, cfg["lam"], cfg["temp"], train_caps, cfg["nn_cands"],
                   cfg.get("self_w", 0.0))
    generated = [set(c for c, _ in p) for p in pooled]
    frac_ret = float(np.mean([p not in g for p, g in zip(preds, generated)]))
    return preds, frac_ret


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--config", help="evaluate the full system described by this json (e.g. configs/consensus_rerank.json)")
    ap.add_argument("--run", help="run directory containing best.pt / vocab.json / args.json")
    ap.add_argument("--feats", help="feature dir (defaults to the run's training features)")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--min_len", type=int, default=1)
    ap.add_argument("--no_repeat", type=int, default=3)
    ap.add_argument("--n_best", type=int, default=1)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--retrieval", action="store_true", help="nearest-neighbour baseline, no decoder")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--lam", type=float, default=0.02)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--knn_device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--out", help="where to write predictions / metrics (default: run dir or runs/retrieval)")
    args = ap.parse_args()

    tr, df = load_split(args.data, "train"), load_split(args.data, args.split)
    refs = df["norm"].tolist()
    train_caps = tr["norm"].tolist()

    if args.config:
        cfg = json.loads(Path(args.config).read_text())
        preds, frac_ret = run_system(cfg, args.split, args.data, args.knn_device, train_caps)
        m = coco_metrics(refs, preds, meteor=True, nltk_meteor=True)
        m["frac_retrieved"] = frac_ret
        name = Path(args.config).stem
        print(f"[{args.split}] {name}\n  {fmt(m)}  retrieved={frac_ret:.3f}")
        out = Path(args.out or "results")
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"image_id": df["image_id"], "reference": refs, "prediction": preds}).to_csv(
            out / f"preds_{args.split}_{name}.csv", index=False)
        (out / f"metrics_{args.split}_{name}.json").write_text(json.dumps({"config": cfg, "metrics": m}, indent=2))
        return

    feats_dir = args.feats or (run_features(args.run)[1] if args.run else "data/features/clip-l14")
    if args.retrieval or args.rerank:
        tr_emb = np.load(Path(feats_dir) / "train_emb.npy")
        q_emb = np.load(Path(feats_dir) / f"{args.split}_emb.npy")
        sims, idxs = knn(q_emb, tr_emb, args.k, exclude_self=(args.split == "train"), device=args.knn_device)
        cons = Consensus(train_caps)

    if args.retrieval:
        preds, name = cons.retrieve(sims, idxs, train_caps, args.temp), f"retrieval_k{args.k}"
    else:
        nbest = decode_nbest(args.run, args.split, args.beam, args.alpha, args.min_len, args.no_repeat, args.n_best)
        if args.rerank:
            preds = rerank(nbest, sims, idxs, cons, args.lam, args.temp)
            name = f"beam{args.beam}_a{args.alpha}_n{args.n_best}_rerank_k{args.k}_l{args.lam}"
        else:
            preds = [h[0][0] for h in nbest]
            name = f"beam{args.beam}_a{args.alpha}"

    m = coco_metrics(refs, preds, meteor=True, nltk_meteor=True)
    print(f"[{args.split}] {name}\n  {fmt(m)}")
    out = Path(args.out or args.run or "runs/retrieval")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"image_id": df["image_id"], "reference": refs, "prediction": preds}).to_csv(
        out / f"preds_{args.split}_{name}.csv", index=False)
    (out / f"metrics_{args.split}_{name}.json").write_text(json.dumps({"config": vars(args), "metrics": m}, indent=2))


if __name__ == "__main__":
    main()
