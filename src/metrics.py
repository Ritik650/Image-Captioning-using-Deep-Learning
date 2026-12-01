"""Caption metrics.

Standard COCO caption metrics (pycocoevalcap): BLEU-1..4, METEOR 1.5 (Java), ROUGE-L, CIDEr-D.
The original notebooks used NLTK's METEOR, which runs noticeably higher than the Java
METEOR used in captioning papers, so it is reported separately as METEOR_nltk.

Captions passed in must already be normalised with common.normalize (one reference per image
in ROCO).
"""
import numpy as np


def coco_metrics(refs, hyps, meteor=True, nltk_meteor=False):
    """refs, hyps: lists of normalised strings (same order). Returns dict of floats."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    gts = {i: [r if r else "empty"] for i, r in enumerate(refs)}
    res = {i: [h if h else "empty"] for i, h in enumerate(hyps)}
    out = {}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    for n, b in enumerate(bleu, 1):
        out[f"BLEU-{n}"] = float(b)
    out["ROUGE-L"] = float(Rouge().compute_score(gts, res)[0])
    out["CIDEr"] = float(Cider().compute_score(gts, res)[0])
    if meteor:
        from pycocoevalcap.meteor.meteor import Meteor

        m = Meteor()
        out["METEOR"] = float(m.compute_score(gts, res)[0])
        del m
    if nltk_meteor:
        from nltk.translate.meteor_score import meteor_score

        out["METEOR_nltk"] = float(np.mean([meteor_score([r.split()], h.split()) for r, h in zip(refs, hyps)]))
    out["avg_len_hyp"] = float(np.mean([len(h.split()) for h in hyps]))
    out["avg_len_ref"] = float(np.mean([len(r.split()) for r in refs]))
    return out


def fmt(m):
    keys = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "METEOR_nltk", "ROUGE-L", "CIDEr", "avg_len_hyp"]
    return "  ".join(f"{k}={m[k]:.4f}" for k in keys if k in m)
