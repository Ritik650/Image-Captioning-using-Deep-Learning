"""Choose the weights of a fused retrieval embedding on the VALIDATION split.

Each candidate blend (see fuse_embeddings.py) is scored by the CIDEr-D of the caption of the most
similar training image for every validation image. The best blend is written with fuse_embeddings'
format, ready for build_neighbors.py and the reranker.

    python src/tune_fusion.py --out data/features/fusedFT \
        --parts data/features/clip-ft/emb data/features/clip-ft/embp data/features/dinov2-b14/embp \
        --grid 0,0.25,0.5,1
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import load_split  # noqa: E402
from fuse_embeddings import fuse  # noqa: E402
from metrics import coco_metrics  # noqa: E402
from retrieval import knn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", nargs="+", required=True, help="<feature dir>/<emb name>")
    ap.add_argument("--grid", default="0,0.25,0.5,1", help="weights tried for every part")
    args = ap.parse_args()
    parts = [p.rsplit("/", 1) for p in args.parts]
    load = lambda s: [np.load(Path(d) / f"{s}_{n}.npy") for d, n in parts]  # noqa: E731
    tr, va = load("train"), load("validation")
    caps = load_split(args.data, "train")["norm"].tolist()
    refs = load_split(args.data, "validation")["norm"].tolist()
    grid = [float(x) for x in args.grid.split(",")]
    res = []
    for w in itertools.product(grid, repeat=len(parts)):
        if sum(w) == 0 or (max(w) < 1 and len(grid) > 1 and 1.0 in grid):  # skip all-zero and rescaled duplicates
            continue
        keep = [i for i, x in enumerate(w) if x > 0]
        q = fuse([va[i] for i in keep], [w[i] for i in keep]).astype(np.float16)
        t = fuse([tr[i] for i in keep], [w[i] for i in keep]).astype(np.float16)
        _, idx = knn(q, t, 1)
        m = coco_metrics(refs, [caps[j] for j in idx[:, 0]], meteor=False)
        res.append((m["CIDEr"], w))
        print(f"{w}  CIDEr {m['CIDEr']:.4f}  BLEU-4 {m['BLEU-4']:.4f}", flush=True)
    res.sort(key=lambda r: -r[0])
    best_c, best_w = res[0]
    print(f"best {best_w}  val retrieval CIDEr {best_c:.4f}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = [i for i, x in enumerate(best_w) if x > 0]
    for s in ("train", "validation", "test"):
        arrs = load(s)
        np.save(out / f"{s}_emb.npy", fuse([arrs[i] for i in keep], [best_w[i] for i in keep]).astype(np.float16))
    (out / "fusion.json").write_text(json.dumps(
        {"parts": [{"dir": parts[i][0], "emb": parts[i][1], "weight": best_w[i]} for i in keep],
         "val_retrieval_cider": best_c, "all": [[c, list(w)] for c, w in res]}, indent=2))


if __name__ == "__main__":
    main()
