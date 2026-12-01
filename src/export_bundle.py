"""Export everything needed to caption new images into one self-contained folder.

The folder is what predict.py and the Streamlit app load (locally, or downloaded from the
Hugging Face Hub when deployed). It contains:
  system.json                 decoding / retrieval / reranker / router configuration
  dec<i>.pt                   decoder weights (fp16) - config and vocabulary are in system.json
  train_<emb>.npy             retrieval embeddings of the ROCO training images (fp16)
  train_captions*.json        normalised + original training captions, train_ids.json
  ltr_model*.txt              LightGBM rerankers ("best": all decoders, "fast": a subset)
  router_text.npy             CLIP text embeddings of the routing prompts
  thumbs.bin, thumbs_offsets.npy  128 px JPEG thumbnails of the training images (shown in the app)
  models/{clip,dinov2,blip}   frozen encoders (fp16 safetensors) and the general-domain captioner

    python src/export_bundle.py --ltr_config configs/ltr.json --out bundle
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import Vocab, load_split, run_features  # noqa: E402

# feature directory -> encoder name used inside the bundle
ARCH = {"data/features/clip-l14": "clip", "data/features/dinov2-b14": "dinov2"}
MODELS = {
    "clip": {"id": "openai/clip-vit-large-patch14", "revision": "32bd64288804d66eefd0ccbe215aa642df71cc41",
             "local": "data/models/clip-vit-large-patch14"},
    "dinov2": {"id": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415", "local": "data/models/dinov2-base"},
    "blip": {"id": "Salesforce/blip-image-captioning-large", "revision": "353689b859fcf0523410b1806dace5fb46ecdf41",
             "local": "data/models/blip-large", "prompt": "a picture of"},
}
RADIOLOGY_PROMPTS = ["a radiology image", "an x-ray image", "a chest x-ray", "a CT scan", "an MRI scan",
                     "an ultrasound image", "an angiography image", "a mammogram", "a PET scan",
                     "a nuclear medicine scan", "a fluoroscopy image", "a medical scan of the body"]
OTHER_PROMPTS = ["a photo", "a photo of people", "a photo of a person", "a photo of an animal", "a photo of a cat",
                 "a photo of a dog", "a photo of a bird", "a photo of a toy", "a photo of food", "a photo of a street",
                 "a photo of a vehicle", "a photo of a room", "a photo of furniture", "a landscape photo",
                 "a photo of a building", "a photo of an object", "a photo of a plant", "a photo of sports",
                 "a screenshot", "a drawing", "a painting", "a cartoon", "a chart or diagram",
                 "a document with text", "a microscope image of cells", "a photo of skin",
                 "a photo taken during surgery", "a black and white photo"]


def norm_dir(d):
    return str(Path(d).as_posix()).rstrip("/")


def write_model_card(out, name):
    """README.md for the Hugging Face Hub repository that hosts the bundle."""
    rows = []
    for label, f in (("best (4 decoders)", f"metrics_test_{name}.json"), ("fast (1 decoder)", "metrics_test_ltr_fast.json")):
        mf = Path("results") / f
        if mf.exists():
            m = json.loads(mf.read_text())["metrics"]
            rows.append(f"| {label} | " + " | ".join(f"{m[k]:.3f}" for k in ("BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr")) + " |")
    rows = "\n".join(rows)
    card = f"""---
license: mit
library_name: pytorch
pipeline_tag: image-to-text
tags: [image-captioning, radiology, medical-imaging, roco, clip, dinov2, streamlit]
---

# ROCO radiology captioner (model bundle)

Model files for the Streamlit app and `src/predict.py` in
[Image-Captioning-using-Deep-Learning](https://github.com/Ritik650/Image-Captioning-using-Deep-Learning).
Radiology images are captioned by a system trained on the ROCO dataset: frozen CLIP ViT-L/14 and DINOv2-base
features, retrieval-augmented Transformer decoders and a LightGBM reranker. Other images are routed to
BLIP-large (Salesforce, BSD-3-Clause, fine-tuned on COCO).

**Not for clinical use.** Captions often describe what similar figures in the literature say rather than what a
particular image shows.

## ROCO test results (8,176 images, one reference each, pycocoevalcap)

| Variant | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---|---|---|---|---|
{rows}

## Contents

| File | What it is |
|---|---|
| `system.json` | Decoding, retrieval, reranker and routing configuration |
| `dec*.pt` | Caption decoders (fp16 state dicts; architecture and vocabulary in `system.json`) |
| `train_*.npy` | Retrieval embeddings of the 65,423 ROCO training images |
| `train_captions*.json`, `train_ids.json` | Training captions (normalised and original) and image ids |
| `thumbs.bin`, `thumbs_offsets.npy` | 128 px thumbnails of the training images, shown as nearest neighbours |
| `ltr_model.txt` | LightGBM reranker |
| `router_text.npy` | CLIP text embeddings used to route radiology vs other images |
| `models/` | fp16 copies of OpenAI CLIP ViT-L/14 (vision tower), Meta DINOv2-base and Salesforce BLIP-large |

ROCO images and captions come from the PubMed Central Open Access subset and keep the licences of their source
articles. CLIP (MIT), DINOv2 (Apache-2.0) and BLIP (BSD-3-Clause) keep their own licences.
"""
    (out / "README.md").write_text(card, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ltr_config", default="configs/ltr.json")
    ap.add_argument("--data", default="data/roco")
    ap.add_argument("--out", default="bundle")
    ap.add_argument("--no_models", action="store_true", help="do not copy encoder / BLIP weights")
    ap.add_argument("--no_thumbs", action="store_true", help="do not write training-image thumbnails")
    ap.add_argument("--fast_variant", default="results/metrics_test_ltr_fast.json",
                    help="metrics file of the fast variant (its config records which decoders it uses)")
    args = ap.parse_args()
    cfg = json.loads(Path(args.ltr_config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    enc_name_of_dir = {norm_dir(e["dir"]): n for n, e in cfg["encoders"].items()}

    # 1. retrieval embeddings: every LTR encoder is a weighted blend of per-encoder embeddings
    retrieval, parts_needed = {}, {}
    for name, e in cfg["encoders"].items():
        fj = Path(e["dir"]) / "fusion.json"
        if fj.exists():
            parts = [(f"{ARCH[norm_dir(p['dir'])]}_{p['emb']}", p["weight"], p["dir"], p["emb"])
                     for p in json.loads(fj.read_text())]
        else:
            parts = [(f"{ARCH[norm_dir(e['dir'])]}_{e['emb']}", 1.0, e["dir"], e["emb"])]
        retrieval[name] = [[p, w] for p, w, _, _ in parts]
        for p, _, d, emb in parts:
            parts_needed[p] = Path(d) / f"train_{emb}.npy"
    for p, src in parts_needed.items():
        np.save(out / f"train_{p}.npy", np.load(src).astype(np.float16))

    # 2. decoders
    decoders = []
    for i, run in enumerate(cfg["runs"]):
        ck = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
        torch.save({k: v.half() for k, v in ck["model"].items()}, out / f"dec{i}.pt")
        feats, nn_dir = run_features(run)
        feats = [feats] if isinstance(feats, str) else feats
        decoders.append({"file": f"dec{i}.pt", "run": run, "cfg": ck["cfg"],
                         "vocab": Vocab.load(Path(run) / "vocab.json").itos,
                         "feats": [ARCH[norm_dir(f)] for f in feats],
                         "nn": enc_name_of_dir.get(norm_dir(nn_dir))})
        assert ck["cfg"].get("n_ret", 0) == 0 or decoders[-1]["nn"], f"{run}: neighbour source not among encoders"

    # 3. training captions
    tr = load_split(args.data, "train")
    (out / "train_captions.json").write_text(json.dumps(tr["norm"].tolist()), encoding="utf-8")
    (out / "train_captions_raw.json").write_text(json.dumps([c.strip() for c in tr["caption"]]), encoding="utf-8")
    (out / "train_ids.json").write_text(json.dumps(tr["image_id"].tolist()))

    if not args.no_thumbs and not (out / "thumbs_offsets.npy").exists():
        import io

        from PIL import Image

        offsets = [0]
        with open(out / "thumbs.bin", "wb") as fh:
            for f in tr["file"]:
                im = Image.open(Path(args.data) / f).convert("RGB")
                im.thumbnail((128, 128), Image.BICUBIC)
                b = io.BytesIO()
                im.save(b, "JPEG", quality=75, optimize=True)
                fh.write(b.getvalue())
                offsets.append(offsets[-1] + b.tell())
        np.save(out / "thumbs_offsets.npy", np.array(offsets, dtype=np.int64))

    # 4. reranker
    ltr_dir = Path(cfg["cache"])
    variants = {"best": {"decoders": list(range(len(cfg["runs"]))), "ltr": "ltr_model.txt",
                         "feature_cols": json.loads((ltr_dir / "feature_cols.json").read_text())}}
    shutil.copy(ltr_dir / "ltr_model.txt", out / "ltr_model.txt")
    fast = json.loads(Path(args.fast_variant).read_text())["config"] if Path(args.fast_variant).exists() else None
    if fast:  # reranker trained on a subset of the decoders (src/ltr.py --keep_runs ... --name ltr_fast)
        shutil.copy(ltr_dir / "ltr_model_ltr_fast.txt", out / "ltr_model_fast.txt")
        variants["fast"] = {"decoders": fast["keep_runs"], "ltr": "ltr_model_fast.txt",
                            "feature_cols": json.loads((ltr_dir / "feature_cols_ltr_fast.json").read_text())}

    # 5. router text embeddings (CLIP text tower is not needed at inference time)
    from transformers import CLIPModel, CLIPTokenizer

    clip_full = CLIPModel.from_pretrained(MODELS["clip"]["local"]).eval()
    tok = CLIPTokenizer.from_pretrained(MODELS["clip"]["local"])
    with torch.no_grad():
        t = clip_full.get_text_features(**tok(RADIOLOGY_PROMPTS + OTHER_PROMPTS, padding=True, return_tensors="pt"))
    np.save(out / "router_text.npy", torch.nn.functional.normalize(t, dim=-1).numpy().astype(np.float32))

    # 6. encoders + general captioner, fp16 safetensors
    if not args.no_models:
        from transformers import AutoModel, BlipForConditionalGeneration, BlipProcessor, CLIPVisionModelWithProjection

        CLIPVisionModelWithProjection.from_pretrained(MODELS["clip"]["local"], torch_dtype=torch.float16) \
            .save_pretrained(out / "models" / "clip", safe_serialization=True)
        AutoModel.from_pretrained(MODELS["dinov2"]["local"], torch_dtype=torch.float16) \
            .save_pretrained(out / "models" / "dinov2", safe_serialization=True)
        BlipForConditionalGeneration.from_pretrained(MODELS["blip"]["local"], torch_dtype=torch.float16) \
            .save_pretrained(out / "models" / "blip", safe_serialization=True)
        BlipProcessor.from_pretrained(MODELS["blip"]["local"]).save_pretrained(out / "models" / "blip")

    system = {
        "description": "ROCO radiology captioner (CLIP ViT-L/14 + DINOv2-base features, retrieval-augmented "
                       "Transformer decoders, learned reranker) + BLIP-large for non-radiology images",
        "models": {k: {kk: vv for kk, vv in v.items() if kk != "local"} for k, v in MODELS.items()},
        "grid": 4,
        "embeddings": sorted(parts_needed),
        "retrieval": retrieval,
        "encoders": cfg["encoders"],
        "decoders": decoders,
        "decodes": cfg["decodes"], "n_best": cfg["n_best"], "no_repeat": cfg["no_repeat"],
        "k": cfg["k"], "n_ret_cands": cfg["n_ret_cands"],
        "variants": variants,
        "display_knn": list(cfg["encoders"])[-1],
        "router": {"n_radiology_prompts": len(RADIOLOGY_PROMPTS), "prompts": RADIOLOGY_PROMPTS + OTHER_PROMPTS,
                   "knn": "clip" if "clip" in cfg["encoders"] else list(cfg["encoders"])[0],
                   "sim_high": 0.80, "sim_low": 0.72},
    }
    (out / "system.json").write_text(json.dumps(system, indent=1))
    write_model_card(out, Path(args.ltr_config).stem)
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"bundle written to {out} ({total / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
