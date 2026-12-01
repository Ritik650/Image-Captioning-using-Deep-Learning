"""Pre-compute, for every image of every split, its K most similar TRAINING images (CLIP cosine).

Training queries exclude themselves (leave-one-out), so a model never sees its own caption.
Writes <feats>/<split>_nn.npy (N, K) int32 indices into train.csv and <split>_nn_sim.npy.

    python src/build_neighbors.py --feats data/features/clip-l14 --k 16
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import knn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="data/features/clip-l14")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    fd = Path(args.feats)
    tr = np.load(fd / "train_emb.npy")
    for s in args.splits:
        q = tr if s == "train" else np.load(fd / f"{s}_emb.npy")
        sims, idxs = knn(q, tr, args.k, exclude_self=(s == "train"), device=args.device)
        np.save(fd / f"{s}_nn.npy", idxs.astype(np.int32))
        np.save(fd / f"{s}_nn_sim.npy", sims.astype(np.float16))
        print(f"{s}: {idxs.shape}  mean top-1 sim {sims[:, 0].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
