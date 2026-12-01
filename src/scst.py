"""Self-critical sequence training (Rennie et al., 2017) with a CIDEr-D reward.

Fine-tunes a cross-entropy checkpoint. For every image n captions are sampled; each sample's
advantage is its CIDEr-D minus the mean CIDEr-D of the other samples of the same image
("new self-critical" baseline, Luo 2020). Checkpoints are selected on a validation subset with
beam search (CIDEr + 2*BLEU-4).

    python src/scst.py --init runs/clip_l14 --out runs/clip_l14_scst
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from cider import CiderD  # noqa: E402
from common import BOS, EOS, PAD, Vocab, load_split  # noqa: E402
from metrics import coco_metrics, fmt  # noqa: E402
from model import load_model  # noqa: E402
from retrieval import RetrievalContext  # noqa: E402
from train import generate, load_feats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--max_len", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=400)
    ap.add_argument("--val_n", type=int, default=2000)
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cand", choices=["beam", "sample"], default="beam",
                    help="training candidates: the beam n-best list (stable) or multinomial samples")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (0 = full epochs)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    init, out = Path(args.init), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ["vocab.json"]:
        shutil.copy(init / f, out / f)
    init_args = json.loads((init / "args.json").read_text())
    (out / "args.json").write_text(json.dumps({**init_args, "scst": vars(args)}, indent=2))

    vocab = Vocab.load(init / "vocab.json")
    tr, va = load_split(args.data, args.train_split), load_split(args.data, "validation")
    tr_f, va_f = load_feats(init_args["feats"], args.train_split), load_feats(init_args["feats"], "validation")
    cider = CiderD(tr["norm"].tolist())
    refs_tr = tr["norm"].tolist()
    prep_cache = {}

    rng = np.random.RandomState(123)
    val_idx = torch.from_numpy(np.sort(rng.choice(len(va), min(args.val_n, len(va)), replace=False)))
    val_refs = [va["norm"].iloc[i] for i in val_idx.tolist()]

    model, ck = load_model(init / "best.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    ctx = (RetrievalContext(vocab, refs_tr, init_args["feats"], model.n_ret, model.cfg["ret_len"])
           if model.n_ret else None)
    val_ret = ctx.get("validation", val_idx) if ctx else None

    def evaluate():
        hyps = generate(model, va_f[val_idx], vocab, beam=args.beam, alpha=1.0, no_repeat=3, ret=val_ret)
        m = coco_metrics(val_refs, hyps, meteor=False)
        return m, m["CIDEr"] + 2 * m["BLEU-4"]

    m0, best = evaluate()
    print(f"init: {fmt(m0)}", flush=True)
    torch.save({**ck, "scst_step": 0}, out / "best.pt")
    history = [{"step": 0, **m0}]

    steps = int(args.epochs * (len(tr) // args.bs))
    if args.max_steps:
        steps = min(steps, args.max_steps)
    perm = torch.randperm(len(tr))
    t0, run_r, run_l = time.time(), 0.0, 0.0
    for step in range(1, steps + 1):
        j = (step - 1) % (len(tr) // args.bs)
        if j == 0 and step > 1:
            perm = torch.randperm(len(tr))
        idx = perm[j * args.bs:(j + 1) * args.bs]
        f = tr_f[idx].cuda(non_blocking=True)
        ret = ctx.get(args.train_split, idx).cuda(non_blocking=True) if ctx else None
        model.eval()  # no dropout: candidate generation and gradient pass see the same network
        if args.cand == "beam":
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hyps = model.beam_search(f, ret=ret, beam=args.n, alpha=1.0, no_repeat=3, n_best=args.n,
                                         max_len=args.max_len)
            rows = []
            for h in hyps:
                toks = [t for t, _ in h]
                rows += toks + [toks[-1]] * (args.n - len(toks))
            seqs = torch.full((len(rows), max(len(t) for t in rows) + 2), PAD, dtype=torch.long)
            for i, t in enumerate(rows):
                seqs[i, : len(t) + 2] = torch.tensor([BOS] + t + [EOS])
            seqs = seqs.cuda()
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                seqs = model.sample(f, ret=ret, n=args.n, max_len=args.max_len)
        caps = [vocab.decode(s[1:]) for s in seqs.tolist()]
        R = np.zeros(len(caps), dtype=np.float32)
        for i, c in enumerate(caps):
            ri = int(idx[i // args.n])
            if ri not in prep_cache:
                prep_cache[ri] = cider.prepare_ref(refs_tr[ri])
            R[i] = cider.score(c, prep_cache[ri])
        R = torch.from_numpy(R).view(-1, args.n)
        adv = (R - (R.sum(1, keepdim=True) - R) / (args.n - 1)).view(-1).cuda()

        inp, tgt = seqs[:, :-1], seqs[:, 1:]
        mask = (tgt != PAD).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(f.repeat_interleave(args.n, 0), inp,
                           None if ret is None else ret.repeat_interleave(args.n, 0))
        logp = F.log_softmax(logits.float(), -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        loss = -(adv[:, None] * logp * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_r += R.mean().item()
        run_l += loss.item()

        if step % args.eval_every == 0 or step == steps:
            m, score = evaluate()
            rec = {"step": step, "train_reward": run_r / args.eval_every, **m, "time": time.time() - t0}
            history.append(rec)
            print(f"step {step}/{steps} reward {run_r / args.eval_every:.3f} loss {run_l / args.eval_every:.4f} | "
                  f"{fmt(m)} | {rec['time']:.0f}s", flush=True)
            run_r, run_l = 0.0, 0.0
            if score > best:
                best = score
                torch.save({"cfg": model.cfg, "model": model.state_dict(), "epoch": ck.get("epoch"),
                            "scst_step": step, "val": rec}, out / "best.pt")
            (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"best val objective {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
