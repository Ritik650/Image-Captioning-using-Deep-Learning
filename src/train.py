"""Train the CLIP-feature Transformer captioner on ROCO.

Example:
    python src/train.py --feats data/features/clip-l14 --out runs/clip_l14_base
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

sys.path.insert(0, str(Path(__file__).parent))
from common import PAD, Grid, Vocab, load_split, amp_dtype  # noqa: E402
from metrics import coco_metrics, fmt  # noqa: E402
from model import CaptionModel  # noqa: E402
from retrieval import RetrievalContext  # noqa: E402


def encode_all(vocab, captions, max_len):
    arr = np.full((len(captions), max_len), PAD, dtype=np.int64)
    for i, c in enumerate(captions):
        ids = vocab.encode(c, max_len)
        arr[i, : len(ids)] = ids
    return torch.from_numpy(arr)


def load_feats(feat_dirs, split):
    return Grid(feat_dirs, split)


@torch.no_grad()
def generate(model, feats, vocab, beam=1, bs=256, ret=None, **kw):
    """ret: optional (N, n_ret, L) retrieved-caption tokens aligned with feats."""
    model.eval()
    out = []
    for i in range(0, len(feats), bs):
        f = feats[i:i + bs].cuda(non_blocking=True)
        r = None if ret is None else ret[i:i + bs].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=amp_dtype()):
            hyps = model.beam_search(f, ret=r, beam=beam, **kw)
        out += [vocab.decode(h[0][0]) for h in hyps]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--feats", nargs="+", default=["data/features/clip-l14"],
                    help="one or more feature dirs; several are concatenated per token")
    ap.add_argument("--nn_dir", default=None, help="dir with <split>_nn.npy for retrieval (default: first --feats)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--enc_layers", type=int, default=2)
    ap.add_argument("--dec_layers", type=int, default=6)
    ap.add_argument("--ff", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--vis_drop", type=float, default=0.0)
    ap.add_argument("--ls", type=float, default=0.1, help="label smoothing")
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--min_freq", type=int, default=5)
    ap.add_argument("--val_n", type=int, default=2000, help="val images used for per-epoch CIDEr")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--n_ret", type=int, default=0, help="retrieved training captions per image (0 = off)")
    ap.add_argument("--ret_len", type=int, default=40, help="max tokens per retrieved caption")
    ap.add_argument("--ret_drop", type=float, default=0.0, help="prob. of dropping a retrieved caption")
    args = ap.parse_args()

    if len(args.feats) == 1:
        args.feats = args.feats[0]
    nn_dir = args.nn_dir or (args.feats if isinstance(args.feats, str) else args.feats[0])
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    tr, va = load_split(args.data, args.train_split), load_split(args.data, "validation")
    vocab = Vocab.build(tr["norm"], args.min_freq)
    vocab.save(out / "vocab.json")
    print(f"vocab {len(vocab)} words | train {len(tr)} | val {len(va)}", flush=True)

    tr_tok = encode_all(vocab, tr["norm"], args.max_len)
    va_tok = encode_all(vocab, va["norm"], args.max_len)
    tr_f, va_f = load_feats(args.feats, args.train_split), load_feats(args.feats, "validation")
    assert len(tr_f) == len(tr) and len(va_f) == len(va), "features / csv mismatch"
    rng = np.random.RandomState(123)
    val_idx = torch.from_numpy(np.sort(rng.choice(len(va), min(args.val_n, len(va)), replace=False)))
    val_refs = [va["norm"].iloc[i] for i in val_idx.tolist()]
    ctx = RetrievalContext(vocab, tr["norm"].tolist(), nn_dir, args.n_ret, args.ret_len) if args.n_ret else None
    val_ret = ctx.get("validation", val_idx) if ctx else None

    model = CaptionModel(len(vocab), feat_dim=tr_f.shape[2], n_vis=tr_f.shape[1], d=args.d, heads=args.heads,
                         enc_layers=args.enc_layers, dec_layers=args.dec_layers, ff=args.ff,
                         dropout=args.dropout, max_len=args.max_len, vis_drop=args.vis_drop,
                         n_ret=args.n_ret, ret_len=args.ret_len, ret_drop=args.ret_drop).cuda()
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "pos" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "pos" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0}],
                            lr=args.lr, betas=(0.9, 0.98))
    steps_per_epoch = len(tr) // args.bs
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    # float16 autocast (GPUs without native bfloat16) needs loss scaling; bfloat16 does not
    scaler = torch.cuda.amp.GradScaler(enabled=amp_dtype() == torch.float16)
    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        perm = torch.randperm(len(tr))
        for s in range(steps_per_epoch):
            idx = perm[s * args.bs:(s + 1) * args.bs]
            tok = tr_tok[idx]
            L = int((tok != PAD).sum(1).max())
            tok = tok[:, :L].cuda(non_blocking=True)
            f = tr_f[idx].cuda(non_blocking=True)
            ret = ctx.get(args.train_split, idx).cuda(non_blocking=True) if ctx else None
            with torch.autocast("cuda", dtype=amp_dtype()):
                logits = model(f, tok[:, :-1], ret)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tok[:, 1:].reshape(-1),
                                   ignore_index=PAD, label_smoothing=args.ls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        tr_loss = run / steps_per_epoch

        # validation: teacher-forced loss on all val + greedy CIDEr on a fixed subset
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype()):
            for i in range(0, len(va), 512):
                tok = va_tok[i:i + 512]
                L = int((tok != PAD).sum(1).max())
                tok = tok[:, :L].cuda()
                ret = ctx.get("validation", torch.arange(i, min(i + 512, len(va)))).cuda() if ctx else None
                logits = model(va_f[i:i + 512].cuda(), tok[:, :-1], ret)
                l = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tok[:, 1:].reshape(-1),
                                    ignore_index=PAD, reduction="sum")
                vl += l.item()
                vn += (tok[:, 1:] != PAD).sum().item()
        hyps = generate(model, va_f[val_idx], vocab, beam=1, ret=val_ret)
        m = coco_metrics(val_refs, hyps, meteor=False)
        rec = {"epoch": ep, "train_loss": tr_loss, "val_loss": vl / vn, **m, "time": time.time() - t0}
        history.append(rec)
        print(f"ep {ep:02d} train {tr_loss:.3f} val {vl / vn:.3f} | {fmt(m)} | {rec['time']:.0f}s", flush=True)
        if m["CIDEr"] > best:
            best = m["CIDEr"]
            torch.save({"cfg": model.cfg, "model": model.state_dict(), "epoch": ep, "val": rec}, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"best greedy val CIDEr {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
