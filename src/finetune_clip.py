"""Contrastive fine-tuning of OpenAI CLIP ViT-L/14 on the ROCO TRAINING image/caption pairs.

Only the training split is used for gradients. The epoch to keep is chosen on the VALIDATION split by
the retrieval metric the captioning system depends on: for each validation image, take the caption of
its most similar training image (projected-embedding cosine) and score those captions with CIDEr-D.
Epoch 0 is the original, un-tuned CLIP, so the log shows directly whether fine-tuning helped.

The lower half of both towers is frozen (cheap, and keeps the general-domain features that the
decoders and the reranker were built on); the upper layers, the projections and the temperature are
trained with a symmetric InfoNCE loss. Horizontal flips are NOT used: captions mention left/right.

Fits a 16 GB T4 / P100 (Kaggle free tier) with the defaults; fp16 autocast + GradScaler on GPUs
without bfloat16.

    python src/finetune_clip.py --out data/models/clip-l14-roco --epochs 3
    python src/extract_features.py --model data/models/clip-l14-roco --out data/features/clip-ft
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).parent))
from common import amp_dtype, load_split  # noqa: E402
from extract_features import NORM, ImageDS, pad_square  # noqa: E402
from metrics import coco_metrics  # noqa: E402
from retrieval import knn  # noqa: E402


class PairDS(Dataset):
    def __init__(self, root, files, captions, tokenizer, size=224, train=True):
        self.root, self.files, self.caps = Path(root), list(files), list(captions)
        self.tok, self.size, self.train = tokenizer, size, train
        mean, std = NORM["clip"]
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.files)

    def _image(self, i):
        im = pad_square(Image.open(self.root / self.files[i]).convert("RGB"))
        if self.train:  # mild random-resized crop (scale 0.8-1, aspect 0.9-1.1), no flip
            s = im.size[0]
            area = s * s * random.uniform(0.8, 1.0)
            ar = math.exp(random.uniform(math.log(0.9), math.log(1.1)))
            w = min(s, int(round(math.sqrt(area * ar))))
            h = min(s, int(round(math.sqrt(area / ar))))
            x0, y0 = random.randint(0, s - w), random.randint(0, s - h)
            im = im.crop((x0, y0, x0 + w, y0 + h))
        im = im.resize((self.size, self.size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
        return (x - self.mean) / self.std

    def __getitem__(self, i):
        return self._image(i), self.caps[i]


def collate(tok):
    def f(batch):
        x = torch.stack([b[0] for b in batch])
        t = tok([b[1] for b in batch], padding=True, truncation=True, max_length=77, return_tensors="pt")
        return x, t["input_ids"], t["attention_mask"]
    return f


@torch.no_grad()
def image_embeddings(model, root, files, bs, workers):
    dl = DataLoader(ImageDS(root, files, 224, "clip"), batch_size=bs, num_workers=workers, pin_memory=True)
    out = []
    model.eval()
    for x in dl:
        with torch.autocast("cuda", dtype=amp_dtype()):
            e = model.get_image_features(pixel_values=x.cuda(non_blocking=True))
        out.append(F.normalize(e.float(), dim=-1).cpu())
    return torch.cat(out).numpy().astype(np.float16)


def retrieval_eval(model, args, tr, va, va_idx):
    """Validation CIDEr / BLEU-4 / ROUGE-L of the top-1 retrieved training caption."""
    t0 = time.time()
    te = image_embeddings(model, args.data, tr["file"], args.eval_bs, args.workers)
    ve = image_embeddings(model, args.data, va["file"].iloc[va_idx], args.eval_bs, args.workers)
    _, idx = knn(ve, te, 1)
    hyps = [tr["norm"].iloc[j] for j in idx[:, 0]]
    refs = va["norm"].iloc[va_idx].tolist()
    m = coco_metrics(refs, hyps, meteor=False)
    return {k: m[k] for k in ("BLEU-4", "ROUGE-L", "CIDEr")} | {"eval_s": round(time.time() - t0)}


def set_trainable(model, freeze_vision, freeze_text):
    for p in model.parameters():
        p.requires_grad = False
    v, t = model.vision_model, model.text_model
    for blk in v.encoder.layers[freeze_vision:]:
        blk.requires_grad_(True)
    v.post_layernorm.requires_grad_(True)
    for blk in t.encoder.layers[freeze_text:]:
        blk.requires_grad_(True)
    t.final_layer_norm.requires_grad_(True)
    model.visual_projection.requires_grad_(True)
    model.text_projection.requires_grad_(True)
    model.logit_scale.requires_grad_(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--out", default="data/models/clip-l14-roco")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--freeze_vision", type=int, default=12, help="frozen bottom ViT layers (of 24)")
    ap.add_argument("--freeze_text", type=int, default=6, help="frozen bottom text layers (of 12)")
    ap.add_argument("--val_n", type=int, default=0, help="validation images for model selection (0 = all)")
    ap.add_argument("--eval_bs", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after this many steps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPTokenizerFast

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = load_split(args.data, "train"), load_split(args.data, "validation")
    va_idx = np.arange(len(va)) if not args.val_n else np.sort(
        np.random.RandomState(123).choice(len(va), args.val_n, replace=False))

    tok = CLIPTokenizerFast.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model).cuda()  # fp32 master weights
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_trainable(model, args.freeze_vision, args.freeze_text)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"train {len(tr)} | val {len(va_idx)} | trainable {n_tr / 1e6:.1f}M params | amp {amp_dtype()}", flush=True)

    history = []
    m0 = retrieval_eval(model, args, tr, va, va_idx)
    history.append({"epoch": 0, **m0})
    print(f"ep 00 (original CLIP) val retrieval {m0}", flush=True)
    best = m0["CIDEr"]
    (out / "history.json").write_text(json.dumps(history, indent=2))

    # training captions: the original text (CLIP's tokenizer lower-cases and handles punctuation)
    ds = PairDS(args.data, tr["file"], tr["caption"], tok, train=True)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True, num_workers=args.workers,
                    pin_memory=True, collate_fn=collate(tok), persistent_workers=args.workers > 0)
    params = [p for n, p in model.named_parameters() if p.requires_grad and n != "logit_scale"]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0},
                             {"params": [model.logit_scale], "weight_decay": 0.0, "lr": args.lr * 10}],
                            lr=args.lr, betas=(0.9, 0.98), eps=1e-6)
    steps = len(dl) if not args.max_steps else min(len(dl), args.max_steps)
    total = steps * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_dtype() == torch.float16)
    labels = torch.arange(args.bs, device="cuda")

    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        for s, (x, ids, am) in enumerate(dl):
            if s >= steps:
                break
            x, ids, am = x.cuda(non_blocking=True), ids.cuda(non_blocking=True), am.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype()):
                ie = model.get_image_features(pixel_values=x)
                te = model.get_text_features(input_ids=ids, attention_mask=am)
            ie, te = F.normalize(ie.float(), dim=-1), F.normalize(te.float(), dim=-1)
            logits = model.logit_scale.exp().clamp(max=100) * ie @ te.T
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                model.logit_scale.clamp_(0, math.log(100))
            run += loss.item()
            if s % 100 == 0:
                print(f"  ep {ep} step {s}/{steps} loss {run / (s + 1):.4f} "
                      f"({(s + 1) * args.bs / (time.time() - t0):.0f} img/s)", flush=True)
        m = retrieval_eval(model, args, tr, va, va_idx)
        rec = {"epoch": ep, "train_loss": run / steps, "train_s": round(time.time() - t0), **m}
        history.append(rec)
        print(f"ep {ep:02d} {rec}", flush=True)
        if m["CIDEr"] > best:
            best = m["CIDEr"]
            # extract_features.py loads this as CLIPVisionModelWithProjection, which reads vision_config
            for sub in (model.config.vision_config, model.config.text_config):
                sub.projection_dim = model.config.projection_dim
            model.save_pretrained(out, safe_serialization=True)
            tok.save_pretrained(out)
            print(f"  saved (best val retrieval CIDEr {best:.4f})", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2))

    if not (out / "config.json").exists():
        print("fine-tuning never beat the original CLIP on validation; nothing saved", flush=True)
    print(f"best val retrieval CIDEr {best:.4f} (original {m0['CIDEr']:.4f})", flush=True)


if __name__ == "__main__":
    main()
