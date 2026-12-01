"""Mean-patch retrieval embedding from stored grid features: <split>_embp.npy = L2-normalised mean of the
4x4 pooled patch tokens in <split>_grid.npy (equal to the mean over all patches, up to fp16 rounding).

Used for CLIP, whose extraction run only stored the projected embedding (DINOv2 extraction writes
<split>_embp.npy itself).

    python src/grid_mean_embedding.py --feats data/features/clip-l14
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="data/features/clip-l14")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    args = ap.parse_args()
    for s in args.splits:
        g = np.load(Path(args.feats) / f"{s}_grid.npy", mmap_mode="r")
        out = np.zeros((len(g), g.shape[2]), np.float16)
        for i in range(0, len(g), 4096):
            m = g[i:i + 4096, 1:].astype(np.float32).mean(1)
            out[i:i + 4096] = m / np.linalg.norm(m, axis=1, keepdims=True)
        np.save(Path(args.feats) / f"{s}_embp.npy", out)
        print(s, out.shape, flush=True)


if __name__ == "__main__":
    main()
