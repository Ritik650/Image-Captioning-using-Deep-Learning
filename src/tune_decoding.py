"""Tune the reranking stage of the full system on the VALIDATION split and write its config.

The n-best lists of every (run, beam, alpha) are pooled, the captions of the nearest training
images are added as candidates, and the candidate with the highest neighbour consensus is kept
(see evaluate.rerank). This script grid-searches the number of retrieved candidates, the
softmax temperature over image similarities and the self-agreement weight, selecting by
CIDEr + 2 * BLEU-4 + ROUGE-L (puts the three on a similar scale). The test split is never used.

    python src/tune_decoding.py --runs runs/clip_l14_ret4 runs/clip_l14 --out configs/consensus_rerank.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import load_split  # noqa: E402
from evaluate import decode_nbest, pool_nbest, rerank  # noqa: E402
from metrics import coco_metrics  # noqa: E402
from retrieval import Consensus, knn  # noqa: E402


def objective(m):
    return m["CIDEr"] + 2 * m["BLEU-4"] + m["ROUGE-L"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--decodes", default="[[3, 1.0], [5, 1.0], [5, 0.5]]", help="json list of [beam, alpha]")
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--n_best", type=int, default=5)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--nn_cands", type=int, nargs="+", default=[0, 3, 5, 8])
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0075, 0.01, 0.015])
    ap.add_argument("--self_ws", type=float, nargs="+", default=[0.0, 0.15, 0.25, 0.35, 0.5])
    ap.add_argument("--out", default="configs/consensus_rerank.json")
    args = ap.parse_args()

    feats = json.loads((Path(args.runs[0]) / "args.json").read_text())["feats"]
    decodes = json.loads(args.decodes)
    va, tr = load_split(args.data, "validation"), load_split(args.data, "train")
    refs, train_caps = va["norm"].tolist(), tr["norm"].tolist()

    pooled = pool_nbest(*[decode_nbest(r, "validation", b, a, 1, 3, args.n_best, data_dir=args.data)
                          for r in args.runs for b, a in decodes])
    sims, idxs = knn(np.load(Path(feats) / "validation_emb.npy"), np.load(Path(feats) / "train_emb.npy"), args.k)
    cons = Consensus(train_caps)

    log, best = [], None
    for n, temp, w in itertools.product(args.nn_cands, args.temps, args.self_ws):
        if n == 0 and w > 0:  # self weight only matters for retrieved candidates
            continue
        preds = rerank(pooled, sims, idxs, cons, 0.0, temp, train_caps, n, w)
        m = coco_metrics(refs, preds, meteor=False)
        log.append({"nn_cands": n, "temp": temp, "self_w": w, **m})
        print(f"nn_cands={n} temp={temp} self_w={w}: B4={m['BLEU-4']:.4f} R={m['ROUGE-L']:.4f} "
              f"C={m['CIDEr']:.4f} len={m['avg_len_hyp']:.1f} obj={objective(m):.4f}", flush=True)
        if best is None or objective(m) > objective(best[1]):
            best = ((n, temp, w), m)

    (n, temp, w), m = best
    cfg = {"description": "Full system tuned on validation by src/tune_decoding.py", "feats": feats,
           "runs": args.runs, "decodes": decodes, "n_best": args.n_best, "no_repeat": 3,
           "k": args.k, "temp": temp, "lam": 0.0, "nn_cands": n, "self_w": w}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(cfg, indent=2))
    Path(args.out).with_suffix(".tune_log.json").write_text(json.dumps(log, indent=2))
    print(f"best: nn_cands={n} temp={temp} self_w={w} -> {args.out}  (val {m})")


if __name__ == "__main__":
    main()
