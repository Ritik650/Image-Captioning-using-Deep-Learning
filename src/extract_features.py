"""Extract frozen CLIP image features for every ROCO image.

For each image we store
  * <split>_grid.npy  (N, 1 + G*G, D) float16 : CLS token + GxG average-pooled patch tokens
                                                from the penultimate ViT layer (decoder memory)
  * <split>_emb.npy   (N, P) float16          : L2-normalised projected CLIP embedding
                                                (used for nearest-neighbour retrieval)
Rows follow the order of data/roco/<split>.csv.

A general-domain encoder (OpenAI CLIP) is used on purpose: biomedical CLIP variants were
pre-trained on PubMed Central figure/caption pairs, which overlap with the ROCO test set.

--arch dinov2 extracts self-supervised DINOv2 features instead (trained on images only, so it
cannot have memorised any caption). For DINOv2, <split>_emb.npy is the L2-normalised CLS token
and <split>_embp.npy the L2-normalised mean patch token; the grid comes from the last layer.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

NORM = {"clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        "dinov2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))}


def pad_square(im):
    w, h = im.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    return canvas


class ImageDS(Dataset):
    def __init__(self, root, files, size, arch="clip"):
        self.root, self.files, self.size = Path(root), list(files), size
        mean, std = NORM[arch]
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        im = Image.open(self.root / self.files[i]).convert("RGB")
        im = pad_square(im).resize((self.size, self.size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
        return (x - self.mean) / self.std


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--out", default="data/features/clip-l14")
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--arch", default="clip", choices=["clip", "dinov2"])
    ap.add_argument("--splits", nargs="+", default=["validation", "test", "train"])
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    from transformers import AutoModel, CLIPVisionModelWithProjection

    dev = "cuda"
    if args.arch == "clip":
        model = CLIPVisionModelWithProjection.from_pretrained(args.model, torch_dtype=torch.float16).to(dev).eval()
        emb_dim = model.config.projection_dim
    else:
        model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float16).to(dev).eval()
        emb_dim = model.config.hidden_size
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        csv = Path(args.data) / f"{split}.csv"
        if not csv.exists():
            print(f"skip {split}: {csv} missing")
            continue
        df = pd.read_csv(csv, keep_default_na=False)
        if (out / f"{split}_emb.npy").exists() and len(np.load(out / f"{split}_emb.npy", mmap_mode="r")) == len(df):
            print(f"skip {split}: already extracted")
            continue
        dl = DataLoader(ImageDS(args.data, df["file"], args.size, args.arch), batch_size=args.batch,
                        num_workers=args.workers, pin_memory=True, persistent_workers=False)
        n_tok = 1 + args.grid * args.grid
        D = model.config.hidden_size
        grid = np.lib.format.open_memmap(out / f"{split}_grid.npy", mode="w+", dtype=np.float16, shape=(len(df), n_tok, D))
        emb = np.zeros((len(df), emb_dim), dtype=np.float16)
        embp = np.zeros((len(df), D), dtype=np.float16)
        k = 0
        for i, x in enumerate(dl):
            x = x.to(dev, non_blocking=True).half()
            o = model(pixel_values=x, output_hidden_states=True)
            # CLIP: penultimate layer; DINOv2: final (layer-normed) layer. (B, 1+P, D)
            h = o.hidden_states[-2] if args.arch == "clip" else o.last_hidden_state
            cls, patches = h[:, :1], h[:, 1:]
            side = int(patches.shape[1] ** 0.5)
            p = patches.transpose(1, 2).reshape(-1, D, side, side).float()
            p = F.adaptive_avg_pool2d(p, args.grid).flatten(2).transpose(1, 2).half()
            b = x.shape[0]
            grid[k:k + b] = torch.cat([cls, p], 1).cpu().numpy()
            e = o.image_embeds if args.arch == "clip" else o.pooler_output
            emb[k:k + b] = F.normalize(e.float(), dim=-1).cpu().numpy()
            embp[k:k + b] = F.normalize(patches.float().mean(1), dim=-1).cpu().numpy()
            k += b
            if i % 100 == 0:
                print(f"{split}: {k}/{len(df)}", flush=True)
        grid.flush()
        del grid
        np.save(out / f"{split}_emb.npy", emb)
        if args.arch != "clip":
            np.save(out / f"{split}_embp.npy", embp)
        print(f"== {split}: wrote {k} rows", flush=True)


if __name__ == "__main__":
    main()
