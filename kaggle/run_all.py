"""End-to-end Kaggle run of the CLIP fine-tuning experiment (Kaggle free tier: GPU T4 x2, Internet on).

In a Kaggle notebook cell, then Save Version -> Save & Run All (Commit):
    !git clone -b kaggle-clip-finetune https://github.com/Ritik650/Image-Captioning-using-Deep-Learning.git /root/work/repo
    exec(open("/root/work/repo/kaggle/run_all.py").read())
"""

# # ROCO captioner: fine-tune CLIP on ROCO, rebuild the system, measure it (Kaggle free GPU)

import json, os, shutil, subprocess, sys, time
from pathlib import Path

BRANCH = "kaggle-clip-finetune"
REPO_URL = "https://github.com/Ritik650/Image-Captioning-using-Deep-Learning.git"
WORK = Path("/root/work")                 # scratch disk (not saved with the notebook)
REPO = WORK / "repo"
OUT = Path("/kaggle/working/outputs")     # saved with the notebook version
FT_EPOCHS, FT_BS = 3, 128
BASELINE = {"val_oof_CIDEr": 0.5139, "test": {"BLEU-4": 0.0777, "METEOR": 0.1060, "ROUGE-L": 0.2317, "CIDEr": 0.4883}}
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()

def run(cmd, log, cwd=None, check=True):
    """Run a shell command, stream its output, keep a log in outputs/logs."""
    (OUT / "logs").mkdir(exist_ok=True)
    print(f"\n$ {cmd}   [{(time.time() - T0) / 3600:.2f} h elapsed]", flush=True)
    with open(OUT / "logs" / log, "a") as f:
        p = subprocess.Popen(cmd, shell=True, cwd=cwd or REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        for line in p.stdout:
            f.write(line); f.flush()
            if not line.lstrip().startswith(("Warning", "warnings.warn")):
                print(line, end="", flush=True)
        p.wait()
    if check and p.returncode:
        raise RuntimeError(f"failed ({p.returncode}): {cmd}  -> see outputs/logs/{log}")
    return p.returncode

run("nvidia-smi --query-gpu=name,memory.total --format=csv", "env.log", cwd="/")

if not REPO.exists():
    run(f"git clone --depth 1 -b {BRANCH} {REPO_URL} {REPO}", "env.log", cwd="/")
run("git log --oneline -1", "env.log")
run("pip install -q 'transformers==4.45.0' 'huggingface_hub>=0.24,<1.0' pycocoevalcap lightgbm==4.6.0 'scikit-learn==1.6.1'", "env.log", cwd="/")
if shutil.which("java") is None:   # METEOR 1.5 (pycocoevalcap) needs Java
    run("apt-get -qq update && apt-get -qq install -y openjdk-17-jre-headless > /dev/null", "env.log", cwd="/")
run("java -version", "env.log", cwd="/")
import nltk; nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)

# ## 1. Data (~40–60 min)

run("python src/prepare_data.py --workers 4", "prepare_data.log")
run("wc -l data/roco/train.csv data/roco/validation.csv data/roco/test.csv", "prepare_data.log")

# ## 2. Fine-tune CLIP on ROCO train (~1–2 h)

ft = "data/models/clip-l14-roco"
cmd = f"python src/finetune_clip.py --out {ft} --epochs {FT_EPOCHS} --workers 4"
if run(cmd + f" --bs {FT_BS}", "finetune_clip.log", check=False):
    print("retrying with a smaller batch (GPU memory)")
    run(cmd + f" --bs {FT_BS // 2}", "finetune_clip.log")
shutil.copy(REPO / ft / "history.json", OUT / "finetune_clip_history.json")
if not (REPO / ft / "config.json").exists():
    raise SystemExit("Fine-tuning did not beat the original CLIP on validation retrieval; stopping here (see history).")
shutil.copytree(REPO / ft, OUT / "clip-l14-roco", dirs_exist_ok=True)
print(json.dumps(json.loads((REPO / ft / "history.json").read_text()), indent=1))

# ## 3. Features, fused retrieval embedding, neighbours (~45 min)

run("python src/extract_features.py --model openai/clip-vit-large-patch14 --out data/features/clip-l14 --batch 128 --workers 4", "features.log")
run(f"python src/extract_features.py --model {ft} --out data/features/clip-ft --batch 128 --workers 4", "features.log")
run("python src/extract_features.py --arch dinov2 --model facebook/dinov2-base --out data/features/dinov2-b14 --batch 128 --workers 4", "features.log")
run("python src/grid_mean_embedding.py --feats data/features/clip-l14", "features.log")
run("python src/grid_mean_embedding.py --feats data/features/clip-ft", "features.log")
# original blend, exactly as in the repo
run("python src/fuse_embeddings.py --out data/features/fusedB --parts data/features/clip-l14/emb:0.5 "
    "data/features/clip-l14/embp:0.25 data/features/dinov2-b14/embp:0.5", "features.log")
# fine-tuned blend: weights chosen on validation retrieval CIDEr
run("python src/tune_fusion.py --out data/features/fusedFT --parts data/features/clip-ft/emb "
    "data/features/clip-ft/embp data/features/dinov2-b14/embp", "fusion.log")
run("python src/build_neighbors.py --feats data/features/fusedFT", "features.log")
shutil.copy(REPO / "data/features/fusedFT/fusion.json", OUT / "fusedFT_fusion.json")

# ## 4. Decoders on fine-tuned CLIP + DINOv2 features (~1.5 h)

feats = "data/features/clip-ft data/features/dinov2-b14"
run(f"python src/train.py --out runs/cdft_ret4 --feats {feats} --nn_dir data/features/fusedFT "
    "--epochs 10 --n_ret 4 --ret_len 32 --ret_drop 0.1", "train_cdft_ret4.log")
run(f"python src/train.py --out runs/cdft_plain --feats {feats} --epochs 11", "train_cdft_plain.log")
for r in ["cdft_ret4", "cdft_plain"]:
    d = OUT / "runs" / r; d.mkdir(parents=True, exist_ok=True)
    for f in ["best.pt", "vocab.json", "args.json", "history.json"]:
        shutil.copy(REPO / "runs" / r / f, d / f)

# ## 5. Reranker: candidates + out-of-fold validation for each variant (~1–1.5 h)

run("python src/ltr.py --config configs/ltr_ft.json --build validation test", "ltr_build.log")
run("python src/ltr.py --config configs/ltr_ft.json --cv", "ltr_cv.log")
run("python src/ltr.py --config configs/ltr_ft.json --keep_runs 0 --name ltr_ft_fast --cv", "ltr_cv.log")
run(f"python src/itm_feature.py --model {ft} --img_emb data/features/clip-ft --cache runs/ltr_ft --out_cache runs/ltr_ft_itm", "ltr_build.log")
run("python src/ltr.py --config configs/ltr_ft_itm.json --cv", "ltr_cv.log")
run("python src/ltr.py --config configs/ltr_ft_itm.json --keep_runs 0 --name ltr_ft_itm_fast --cv", "ltr_cv.log")

variants = {  # name -> (config, extra args, cv metrics file)
    "ltr_ft": ("configs/ltr_ft.json", "", "runs/ltr_ft/cv_metrics.json"),
    "ltr_ft_fast": ("configs/ltr_ft.json", "--keep_runs 0 --name ltr_ft_fast", "runs/ltr_ft/cv_metrics_ltr_ft_fast.json"),
    "ltr_ft_itm": ("configs/ltr_ft_itm.json", "", "runs/ltr_ft_itm/cv_metrics.json"),
    "ltr_ft_itm_fast": ("configs/ltr_ft_itm.json", "--keep_runs 0 --name ltr_ft_itm_fast", "runs/ltr_ft_itm/cv_metrics_ltr_ft_itm_fast.json"),
}
val = {k: json.loads((REPO / v[2]).read_text()) for k, v in variants.items()}
print(f"{'variant':18s} {'BLEU-4':>7s} {'METEOR':>7s} {'ROUGE-L':>7s} {'CIDEr':>7s}")
print(f"{'baseline (repo)':18s} {0.0824:7.4f} {0.1104:7.4f} {0.2360:7.4f} {BASELINE['val_oof_CIDEr']:7.4f}")
for k, m in val.items():
    print(f"{k:18s} {m['BLEU-4']:7.4f} {m['METEOR']:7.4f} {m['ROUGE-L']:7.4f} {m['CIDEr']:7.4f}")
best = max(val, key=lambda k: val[k]["CIDEr"])
print("chosen on validation:", best)

# ## 6. Test split — scored once, for the variant chosen on validation

cfg, extra, _ = variants[best]
run(f"python src/ltr.py --config {cfg} {extra} --fit --split test", "ltr_test.log")
test = json.loads((REPO / f"results/metrics_test_{best}.json").read_text())["metrics"]
summary = {"chosen_variant": best, "validation_oof": val, "test": test, "baseline": BASELINE,
           "finetune_history": json.loads((REPO / ft / "history.json").read_text()),
           "fusion": json.loads((REPO / "data/features/fusedFT/fusion.json").read_text())["parts"],
           "hours": round((time.time() - T0) / 3600, 2)}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
for f in (REPO / "results").glob(f"*_{best}.*"):
    shutil.copy(f, OUT / f.name)
for c in ["runs/ltr_ft", "runs/ltr_ft_itm"]:
    for f in (REPO / c).glob("*.json"): shutil.copy(f, OUT / f"{Path(c).name}_{f.name}")
    for f in (REPO / c).glob("ltr_model*.txt"): shutil.copy(f, OUT / f"{Path(c).name}_{f.name}")
print(f"\nTEST ({best}) vs baseline")
for k in ["BLEU-4", "METEOR", "ROUGE-L", "CIDEr"]:
    print(f"  {k:8s} {test[k]:.4f}  (baseline {BASELINE['test'][k]:.4f}, {100 * (test[k] / BASELINE['test'][k] - 1):+.1f}%)")
