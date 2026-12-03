"""Print the README results table from results/metrics_test_*.json (so the README never drifts from the files).

    python src/write_readme_tables.py
"""
import json
from pathlib import Path

ROWS = [
    ("retrieval_top1", "Retrieval: caption of the most similar training image (CLIP)"),
    ("retrieval_top1_clip_dinov2", "Retrieval with the CLIP + DINOv2 blended embedding"),
    ("decoder_plain", "Transformer decoder on CLIP features, beam search"),
    ("decoder_retrieval_aug", "Retrieval-augmented decoder on CLIP features"),
    ("decoder_clip_dinov2", "Decoder on CLIP + DINOv2 features"),
    ("decoder_clip_dinov2_retrieval_aug", "Retrieval-augmented decoder on CLIP + DINOv2 features"),
    ("consensus_rerank", "Previous system: 2 decoders + retrieved captions, consensus reranking"),
    ("ltr", "Learned reranker (best): 4 decoders + retrieved captions"),
    ("ltr_fast", "Learned reranker (fast): 1 decoder + retrieved captions"),
    ("ltr_ft_itm", "**Current (best): CLIP fine-tuned on ROCO, 2 decoders, reranker with image-caption matching**"),
    ("ltr_ft_itm_fast", "**Current (fast): CLIP fine-tuned on ROCO, 1 decoder, reranker with image-caption matching**"),
]
KEYS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr"]


def main():
    ms = {}
    for name, _ in ROWS:
        f = Path("results") / f"metrics_test_{name}.json"
        if f.exists():
            ms[name] = json.loads(f.read_text())["metrics"]
    best = {k: max(m[k] for m in ms.values()) for k in KEYS}
    print("| System | " + " | ".join(KEYS) + " |")
    print("|---|" + "---|" * len(KEYS))
    for name, label in ROWS:
        if name not in ms:
            continue
        cells = []
        for k in KEYS:
            v = f"{ms[name][k]:.3f}"
            cells.append(f"**{v}**" if abs(ms[name][k] - best[k]) < 1e-12 else v)
        print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
