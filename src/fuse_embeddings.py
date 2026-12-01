"""Fuse several L2-normalised image embeddings into one retrieval embedding.

The fused vector is concat_i(sqrt(w_i) * e_i) / sqrt(sum_i w_i), so the cosine similarity of two
fused vectors equals the weighted average of the per-encoder cosine similarities. Any blend of
encoders can therefore be searched with the same single-matrix kNN code.

    python src/fuse_embeddings.py --out data/features/fused \
        --parts data/features/clip-l14/emb:0.5 data/features/clip-l14/embp:0.25 \
                data/features/dinov2-l14/embp:0.5
"""
import argparse
import json
from pathlib import Path

import numpy as np


def fuse(arrays, weights):
    tot = float(sum(weights))
    return np.concatenate([np.sqrt(w / tot) * a.astype(np.float32) for a, w in zip(arrays, weights)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", nargs="+", required=True, help="<feature dir>/<emb name>:<weight>")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    args = ap.parse_args()
    parts = []
    for p in args.parts:
        path, w = p.rsplit(":", 1)
        d, name = path.rsplit("/", 1)
        parts.append((d, name, float(w)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in args.splits:
        arrs = [np.load(Path(d) / f"{s}_{n}.npy") for d, n, _ in parts]
        f = fuse(arrs, [w for *_, w in parts]).astype(np.float16)
        np.save(out / f"{s}_emb.npy", f)
        print(s, f.shape, flush=True)
    (out / "fusion.json").write_text(json.dumps([{"dir": d, "emb": n, "weight": w} for d, n, w in parts], indent=2))


if __name__ == "__main__":
    main()
