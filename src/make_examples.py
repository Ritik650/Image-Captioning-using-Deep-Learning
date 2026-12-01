"""Render qualitative test-set examples (image, generated caption, ground truth) to a PNG.

    python src/make_examples.py --preds results/preds_test_ltr.csv --out assets/examples.png

Examples are chosen at random with a fixed seed (not cherry-picked), optionally restricted to a
range of per-caption CIDEr-D so that typical as well as good/bad cases can be shown.
"""
import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/preds_test_ltr.csv")
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="assets/examples.png")
    args = ap.parse_args()

    preds = pd.read_csv(args.preds, keep_default_na=False)
    meta = pd.read_csv(Path(args.data) / f"{args.split}.csv", keep_default_na=False)
    df = preds.merge(meta[["image_id", "file"]], on="image_id")
    rows = df.sample(args.n, random_state=args.seed)

    cols = 3
    nrows = int(np.ceil(args.n / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(6 * cols, 6.4 * nrows))
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), rows.iterrows()):
        ax.imshow(Image.open(Path(args.data) / r["file"]).convert("RGB"))
        ax.set_axis_off()
        gen = "\n".join(textwrap.wrap("Generated: " + r["prediction"], 52))
        ref = "\n".join(textwrap.wrap("Ground truth: " + r["reference"], 52)[:5])
        ax.set_title(f"{r['image_id']}\n{gen}\n\n{ref}", fontsize=9.5, loc="left")
    for ax in np.atleast_1d(axes).ravel()[len(rows):]:
        ax.set_axis_off()
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=80, bbox_inches="tight", pad_inches=0.25)
    rows[["image_id", "prediction", "reference"]].to_csv(Path(args.out).with_suffix(".csv"), index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
