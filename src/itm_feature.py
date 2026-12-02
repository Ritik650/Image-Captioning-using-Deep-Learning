"""Add image-caption matching features from the fine-tuned CLIP to a reranker candidate table.

For every (image, candidate caption) row of runs/<cache>/cands_<split>.pkl, the cosine between the
image's fine-tuned CLIP embedding and the candidate's fine-tuned CLIP text embedding is added, plus
its rank, gap to the best and z-score within the image. The extended table is written to --out_cache
so the original cache (and the reranker trained on it) stays untouched.

    python src/itm_feature.py --model data/models/clip-l14-roco --img_emb data/features/clip-ft \
        --cache runs/ltr_ft --out_cache runs/ltr_ft_itm --splits validation test
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


@torch.no_grad()
def text_embeddings(model, tok, texts, bs=512):
    out = []
    for i in range(0, len(texts), bs):
        t = tok(texts[i:i + bs], padding=True, truncation=True, max_length=77, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            e = model.get_text_features(**t)
        out.append(F.normalize(e.float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fine-tuned CLIPModel directory")
    ap.add_argument("--img_emb", required=True, help="feature dir with <split>_emb.npy from that model")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out_cache", required=True)
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPTokenizerFast

    model = CLIPModel.from_pretrained(args.model, torch_dtype=torch.float16).cuda().eval()
    tok = CLIPTokenizerFast.from_pretrained(args.model)
    out = Path(args.out_cache)
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        df = pd.read_pickle(Path(args.cache) / f"cands_{split}.pkl")
        img = np.load(Path(args.img_emb) / f"{split}_emb.npy").astype(np.float32)
        uniq, inv = np.unique(df["cand"].to_numpy(), return_inverse=True)
        txt = text_embeddings(model, tok, [c if c else "empty" for c in uniq.tolist()])
        q = df["q"].to_numpy()
        s = np.einsum("nd,nd->n", img[q], txt[inv])
        g = pd.Series(s).groupby(q)
        df["itm"] = s
        df["itm_gap"] = s - g.transform("max").to_numpy()
        df["itm_z"] = (s - g.transform("mean").to_numpy()) / (g.transform("std").fillna(0).to_numpy() + 1e-6)
        df["itm_rank"] = g.rank(ascending=False, method="min").to_numpy()
        df.to_pickle(out / f"cands_{split}.pkl")
        print(f"[{split}] {len(df)} rows, {len(uniq)} unique captions, mean itm {s.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
