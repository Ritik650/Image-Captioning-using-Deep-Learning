"""Learned reranker (learning to rank) for the full system.

For every image, the candidate captions are
  * the pooled beam-search n-best lists of every (decoder, beam, alpha) in the config, and
  * the captions of the n_ret_cands most similar TRAINING images under each retrieval encoder.
Each candidate gets ~70 features: neighbour consensus (TF-IDF n-gram agreement with the captions
of the k most similar training images, at several temperatures, from each encoder), the neighbour
weight on exact matches, retrieval rank / similarity, beam scores, forced-decoding log-probabilities
under every decoder, length and training-set frequency.

A LightGBM model is trained on the VALIDATION split to predict each candidate's sentence-level
CIDEr-D (+ ROUGE-L and BLEU) against the reference, and the highest-scoring candidate is returned.
Validation numbers are out-of-fold (5-fold, grouped by image); the final model is trained on all
validation images and applied to the test split once.

    python src/ltr.py --config configs/ltr.json --build validation test   # candidate features
    python src/ltr.py --config configs/ltr.json --cv                       # out-of-fold val metrics
    python src/ltr.py --config configs/ltr.json --fit --split test         # final test evaluation
"""
import argparse
import contextlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from cider import CiderD, _ngrams  # noqa: E402
from common import PAD, UNK, Grid, Vocab, load_split, run_features, amp_dtype  # noqa: E402
from evaluate import decode_nbest  # noqa: E402
from metrics import coco_metrics, fmt  # noqa: E402
from model import load_model  # noqa: E402
from retrieval import Consensus, RetrievalContext, knn  # noqa: E402


# ----------------------------------------------------------------------------- targets
def lcs(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hyp, ref, beta=1.2):
    """pycocoevalcap ROUGE-L for a single reference."""
    h, r = hyp.split(), ref.split()
    if not h or not r:
        return 0.0
    m = lcs(h, r)
    p, rec = m / len(h), m / len(r)
    if p == 0 or rec == 0:
        return 0.0
    return ((1 + beta ** 2) * p * rec) / (rec + beta ** 2 * p)


def sent_bleu4(hyp, ref_ngrams, ref_len):
    """Smoothed sentence BLEU-4 (add-one on n>1, Lin & Och 2004)."""
    h = hyp.split()
    if not h:
        return 0.0
    hng = _ngrams(h, 4)
    logp = 0.0
    for n in range(4):
        tot = max(len(h) - n, 0)
        match = sum(min(c, ref_ngrams[n].get(g, 0)) for g, c in hng[n].items())
        if n == 0:
            if match == 0:
                return 0.0
            logp += math.log(match / tot)
        else:
            logp += math.log((match + 1) / (tot + 1))
    bp = min(0.0, 1 - ref_len / len(h))
    return math.exp(bp + logp / 4)


def candidate_targets(refs, q, cands):
    cider = CiderD(refs)
    prep = [cider.prepare_ref(r) for r in refs]
    rng = [_ngrams(r.split(), 4) for r in refs]
    rl = [len(r.split()) for r in refs]
    c = np.array([cider.score(h, prep[i]) for i, h in zip(q, cands)])
    r = np.array([rouge_l(h, refs[i]) for i, h in zip(q, cands)])
    b = np.array([sent_bleu4(h, rng[i], rl[i]) for i, h in zip(q, cands)])
    return c, r, b


# ----------------------------------------------------------------------------- features
@torch.no_grad()
def score_captions(model, vocab, grid, ret_fn, q, cands, max_tokens=4096):
    """Forced-decoding log-probability of caption cands[i] for image q[i] under `model`.

    grid[idx] -> (B, n_vis, D) visual features of those images; ret_fn(idx) -> their retrieved-caption
    tokens (retrieval-augmented decoders) or None. Returns (sum, per-token mean, UNK rate) arrays.
    """
    dev = next(model.parameters()).device
    toks = [vocab.encode(c, model.max_len) for c in cands]
    order = np.argsort([len(t) for t in toks], kind="stable")
    s_sum, s_n, s_unk = np.zeros(len(cands)), np.zeros(len(cands)), np.zeros(len(cands))
    batches, i = [], 0  # length-sorted batches of at most max_tokens target tokens (bounds GPU memory)
    while i < len(order):
        L = len(toks[order[min(i + 7, len(order) - 1)]])
        n = max(8, max_tokens // max(L, 1))
        while True:  # shrink until the longest sequence in the batch fits the budget
            L = max(len(toks[j]) for j in order[i:i + n])
            if n * L <= max_tokens or n <= 8:
                break
            n = max(8, max_tokens // L)
        batches.append(order[i:i + n])
        i += n
    for ids in batches:
        L = max(len(toks[j]) for j in ids)
        T = torch.full((len(ids), L), PAD, dtype=torch.long)
        for r, j in enumerate(ids):
            T[r, : len(toks[j])] = torch.tensor(toks[j])
        qi = torch.as_tensor(q[ids])
        uq, inv = torch.unique(qi, return_inverse=True)  # encode every image once, not once per candidate
        ret = ret_fn(uq).to(dev) if ret_fn else None
        T = T.to(dev)
        amp = torch.autocast("cuda", dtype=amp_dtype()) if dev.type == "cuda" else contextlib.nullcontext()
        with amp:
            mem, mask = model.encode(grid[uq].to(dev), ret)
            inv = inv.to(dev)
            logits = model.decode(mem[inv], T[:, :-1], mem_mask=None if mask is None else mask[inv])
        logits = logits.float()
        lp = logits.gather(-1, T[:, 1:, None]).squeeze(-1) - torch.logsumexp(logits, -1)
        del logits
        mask = T[:, 1:] != PAD
        s_sum[ids] = (lp * mask).sum(1).cpu().numpy()
        s_n[ids] = mask.sum(1).cpu().numpy()
        s_unk[ids] = (T[:, 1:] == UNK).sum(1).cpu().numpy()
    return s_sum, s_sum / np.maximum(s_n, 1), s_unk / np.maximum(s_n, 1)


def forced_logprob(run, split, q, cands, data_dir):
    """score_captions for a training run on a stored split."""
    model, _ = load_model(Path(run) / "best.pt")
    vocab = Vocab.load(Path(run) / "vocab.json")
    feats_dirs, nn_dir = run_features(run)
    grid = Grid(feats_dirs, split)
    ret_fn = None
    if model.n_ret:
        caps = load_split(data_dir, "train")["norm"].tolist()
        ctx = RetrievalContext(vocab, caps, nn_dir, model.n_ret, model.cfg["ret_len"])
        ret_fn = lambda qi: ctx.get(split, qi)  # noqa: E731
    out = score_captions(model, vocab, grid, ret_fn, q, cands)
    del model
    torch.cuda.empty_cache()
    return out


def candidate_frame(lists, nn, caps, train_freq, cons, cfg):
    """Candidates and their decoder-independent features for N query images.

    lists: one entry per (decoder, beam, alpha), each a per-image n-best list [(caption, score), ...]
    nn:    {encoder name: (sims, idxs)}, the k most similar TRAINING images per query, best first
    Used both offline (build) and by the app, so a deployed caption is chosen exactly as evaluated.
    """
    N = len(next(iter(nn.values()))[0])
    rows = []  # one dict per (query, candidate)
    for qi in range(N):
        d = {}
        for li, nb in enumerate(lists):
            for r, (c, s) in enumerate(nb[qi]):
                e = d.setdefault(c, {"gen": 1})
                e[f"l{li}_s"], e[f"l{li}_r"] = s, r
        for name, (sims, idxs) in nn.items():
            for j in range(cfg["n_ret_cands"]):
                c = caps[idxs[qi, j]]
                d.setdefault(c, {"gen": 0})
        for c, e in d.items():
            e["q"], e["cand"] = qi, c
            rows.append(e)
    df = pd.DataFrame(rows)
    for li in range(len(lists)):  # make sure every list column exists (a list may contribute nothing)
        for k in ("s", "r"):
            if f"l{li}_{k}" not in df:
                df[f"l{li}_{k}"] = np.nan
    q = df["q"].to_numpy()
    cands = df["cand"].tolist()
    df["n_lists"] = df[[f"l{li}_s" for li in range(len(lists))]].notna().sum(1)
    df["best_list_rank"] = df[[f"l{li}_r" for li in range(len(lists))]].min(1)
    df["len"] = [len(c.split()) for c in cands]
    df["train_freq"] = [train_freq.get(c, 0) for c in cands]

    M = cons.embed(cands).tocsr()
    starts = np.searchsorted(q, np.arange(N + 1))
    for name, (sims, idxs) in nn.items():
        temps = cfg["encoders"][name]["temps"]
        out = {f"{name}_{k}": np.full(len(df), np.nan) for k in
               [f"ex_t{t}" for t in temps] + [f"soft_t{t}" for t in temps]
               + [f"ex_u{u}" for u in (5, 20, 100)] + [f"soft_u{u}" for u in (5, 20, 100)]
               + ["rank", "rank_sim", "rank_gap", "max_soft", "top5_soft"]}
        W = {t: cons.weights(sims, t) for t in temps}
        nlen = np.array([[len(caps[j].split()) for j in row[:5]] for row in idxs]).mean(1)
        for qi in range(N):
            a, b = starts[qi], starts[qi + 1]
            C = (M[a:b] @ cons.train_mat[idxs[qi]].T).toarray()
            ex = C > 0.999
            soft = np.where(ex, 0.0, C)
            for t in temps:
                out[f"{name}_ex_t{t}"][a:b] = ex @ W[t][qi]
                out[f"{name}_soft_t{t}"][a:b] = soft @ W[t][qi]
            for u in (5, 20, 100):
                out[f"{name}_ex_u{u}"][a:b] = ex[:, :u].mean(1)
                out[f"{name}_soft_u{u}"][a:b] = soft[:, :u].mean(1)
            has = ex.any(1)
            first = np.where(has, ex.argmax(1), -1)
            out[f"{name}_rank"][a:b] = np.where(has, first, np.nan)
            out[f"{name}_rank_sim"][a:b] = np.where(has, sims[qi, np.maximum(first, 0)], np.nan)
            out[f"{name}_rank_gap"][a:b] = np.where(has, sims[qi, 0] - sims[qi, np.maximum(first, 0)], np.nan)
            out[f"{name}_max_soft"][a:b] = soft.max(1)
            out[f"{name}_top5_soft"][a:b] = np.sort(soft, 1)[:, -5:].mean(1)
        for k, v in out.items():
            df[k] = v
        df[f"{name}_q_top1"] = sims[q, 0]
        df[f"{name}_q_gap12"] = sims[q, 0] - sims[q, 1]
        df[f"{name}_q_gap1_10"] = sims[q, 0] - sims[q, 9]
        df[f"{name}_nn_len5"] = nlen[q]
    df["len_ratio"] = df["len"] / df[f"{next(iter(nn))}_nn_len5"]
    return df


def build(cfg, split, data_dir="data/roco"):
    t0 = time.time()
    caps = load_split(data_dir, "train")["norm"].tolist()
    refs = load_split(data_dir, split)["norm"].tolist()

    lists = [decode_nbest(run, split, b, a, 1, cfg["no_repeat"], cfg["n_best"], data_dir=data_dir)
             for run in cfg["runs"] for b, a in cfg["decodes"]]
    nn = {}
    for name, e in cfg["encoders"].items():
        qe = np.load(Path(e["dir"]) / f"{split}_{e['emb']}.npy")
        te = np.load(Path(e["dir"]) / f"train_{e['emb']}.npy")
        nn[name] = knn(qe, te, cfg["k"])
    print(f"[{split}] decoded + knn {time.time() - t0:.0f}s", flush=True)

    df = candidate_frame(lists, nn, caps, Counter(caps), Consensus(caps), cfg)
    print(f"[{split}] {len(df)} candidates ({len(df) / len(refs):.1f}/image) {time.time() - t0:.0f}s", flush=True)
    q, cands = df["q"].to_numpy(), df["cand"].tolist()
    for ri, run in enumerate(cfg["runs"]):
        s, m, u = forced_logprob(run, split, q, cands, data_dir)
        df[f"m{ri}_lp_sum"], df[f"m{ri}_lp_mean"], df[f"m{ri}_unk"] = s, m, u
    print(f"[{split}] forced log-probs {time.time() - t0:.0f}s", flush=True)

    c, r, b = candidate_targets(refs, q, cands)
    df["y_cider"], df["y_rouge"], df["y_bleu"] = c, r, b
    print(f"[{split}] targets {time.time() - t0:.0f}s", flush=True)
    return df


def subset_runs(df, keep, n_runs, n_dec):
    """The exact candidate table a build with only the runs `keep` (indices into cfg["runs"]) would give.

    Lists / models are renumbered in the order of `keep`; candidates produced only by dropped decoders
    disappear (or count as retrieved-only when they are also a neighbour's caption)."""
    keep_lists = [r * n_dec + d for r in keep for d in range(n_dec)]
    drop_lists = [i for i in range(n_runs * n_dec) if i not in keep_lists]
    in_kept = df[[f"l{i}_s" for i in keep_lists]].notna().any(axis=1)
    d = df[(df["gen"] == 0) | in_kept].copy()
    d.loc[~in_kept.loc[d.index], "gen"] = 0
    d = d.drop(columns=[f"l{i}_{k}" for i in drop_lists for k in "sr"]
               + [f"m{r}_{k}" for r in range(n_runs) if r not in keep for k in ("lp_sum", "lp_mean", "unk")])
    ren = {f"l{i}_{k}": f"l{j}_{k}" for j, i in enumerate(keep_lists) for k in "sr"}
    ren.update({f"m{r}_{k}": f"m{j}_{k}" for j, r in enumerate(keep) for k in ("lp_sum", "lp_mean", "unk")})
    d = d.rename(columns=ren)
    d["n_lists"] = d[[f"l{j}_s" for j in range(len(keep_lists))]].notna().sum(1)
    d["best_list_rank"] = d[[f"l{j}_r" for j in range(len(keep_lists))]].min(1)
    return d.reset_index(drop=True)


# ----------------------------------------------------------------------------- learning
TARGET_COLS = ["y_cider", "y_rouge", "y_bleu"]


def feature_cols(df):
    return [c for c in df.columns if c not in ("q", "cand", *TARGET_COLS)]


def make_target(df, tw):
    return (df["y_cider"] + tw.get("rouge", 0) * df["y_rouge"] + tw.get("bleu", 0) * df["y_bleu"]).to_numpy()


def fit_model(X, y, q, params, rounds):
    import lightgbm as lgb

    p = dict(params)
    obj = p.get("objective", "regression")
    if obj == "lambdarank":
        # integer relevance: target rank-quantised within each image (0 = worst .. 15 = best)
        lab = np.zeros(len(y), dtype=np.int32)
        starts = np.r_[0, np.flatnonzero(np.diff(q)) + 1, len(q)]
        for a, b in zip(starts[:-1], starts[1:]):
            mx = y[a:b].max()
            lab[a:b] = 0 if mx <= 0 else np.round(15 * y[a:b] / mx)
        ds = lgb.Dataset(X, lab, group=np.diff(starts))
        p.setdefault("label_gain", [2 ** i - 1 for i in range(16)])
    else:
        yy = y.copy()
        if p.pop("center", True):  # only the within-image order matters
            yy = yy - pd.Series(y).groupby(q).transform("mean").to_numpy()
        ds = lgb.Dataset(X, yy)
    p.setdefault("verbosity", -1)
    return lgb.train(p, ds, num_boost_round=rounds)


def pick(df, score):
    best = pd.Series(score).groupby(df["q"].to_numpy()).idxmax().to_numpy()
    return df["cand"].to_numpy()[best].tolist(), best


def cross_val(df, params, rounds, tw, folds=5, seed=0):
    q = df["q"].to_numpy()
    X = df[feature_cols(df)].to_numpy(np.float32)
    y = make_target(df, tw)
    uq = np.unique(q)
    rs = np.random.RandomState(seed)
    fold_of = dict(zip(uq, rs.randint(0, folds, len(uq))))
    f = np.array([fold_of[x] for x in q])
    oof = np.zeros(len(df))
    for k in range(folds):
        tr, te = f != k, f == k
        m = fit_model(X[tr], y[tr], q[tr], params, rounds)
        oof[te] = m.predict(X[te])
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ltr.json")
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--build", nargs="*", default=[])
    ap.add_argument("--cv", action="store_true", help="out-of-fold metrics on validation")
    ap.add_argument("--fit", action="store_true", help="train on validation, evaluate --split")
    ap.add_argument("--split", default="test", help="split to evaluate after --fit ('none' = only save the model)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--keep_runs", type=int, nargs="+", default=None,
                    help="use only these decoders (indices into cfg['runs']), e.g. a faster variant")
    ap.add_argument("--name", default=None, help="name of this variant (default: config name)")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    cache = Path(cfg["cache"])
    cache.mkdir(parents=True, exist_ok=True)

    for split in args.build:
        build(cfg, split, args.data).to_pickle(cache / f"cands_{split}.pkl")

    lgb_cfg = cfg["lgb"]
    name = args.name or Path(args.config).stem
    sfx = "" if name == Path(args.config).stem else "_" + name

    def load(split):
        d = pd.read_pickle(cache / f"cands_{split}.pkl")
        if args.keep_runs is not None:
            d = subset_runs(d, args.keep_runs, len(cfg["runs"]), len(cfg["decodes"]))
        return d

    if args.cv:
        df = load("validation")
        refs = load_split(args.data, "validation")["norm"].tolist()
        oracle, _ = pick(df, make_target(df, cfg["target"]))
        print("oracle  ", fmt(coco_metrics(refs, oracle, meteor=False)))
        oof = cross_val(df, lgb_cfg["params"], lgb_cfg["rounds"], cfg["target"])
        preds, _ = pick(df, oof)
        m = coco_metrics(refs, preds, meteor=True)
        m["frac_retrieved"] = float(1 - df["gen"].to_numpy()[pick(df, oof)[1]].mean())
        print("ltr OOF ", fmt(m), f"retrieved={m['frac_retrieved']:.3f}", flush=True)
        (cache / f"cv_metrics{sfx}.json").write_text(json.dumps(m, indent=2))

    if args.fit:
        tr = load("validation")
        cols = feature_cols(tr)
        model = fit_model(tr[cols].to_numpy(np.float32), make_target(tr, cfg["target"]), tr["q"].to_numpy(),
                          lgb_cfg["params"], lgb_cfg["rounds"])
        model.save_model(str(cache / f"ltr_model{sfx}.txt"))
        (cache / f"feature_cols{sfx}.json").write_text(json.dumps(cols))
        if args.split == "none":
            return
        te = load(args.split)
        preds, best = pick(te, model.predict(te[cols].to_numpy(np.float32)))
        df = load_split(args.data, args.split)
        m = coco_metrics(df["norm"].tolist(), preds, meteor=True, nltk_meteor=True)
        m["frac_retrieved"] = float(1 - te["gen"].to_numpy()[best].mean())
        print(f"[{args.split}] {name}\n  {fmt(m)}  retrieved={m['frac_retrieved']:.3f}")
        out = Path(args.out)
        pd.DataFrame({"image_id": df["image_id"], "reference": df["norm"], "prediction": preds}).to_csv(
            out / f"preds_{args.split}_{name}.csv", index=False)
        (out / f"metrics_{args.split}_{name}.json").write_text(json.dumps({"config": dict(cfg, keep_runs=args.keep_runs), "metrics": m}, indent=2))


if __name__ == "__main__":
    main()
