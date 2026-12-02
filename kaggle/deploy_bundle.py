"""Kaggle: rebuild the fine-tuned-CLIP system from a finished kaggle/run_all.py version, export the app bundle,
check it end to end, and replace the files of the Hugging Face bundle repository the Streamlit app downloads.

Notebook settings: GPU T4 x2, Internet on, Add Input -> the notebook version that ran kaggle/run_all.py,
and Add-ons -> Secrets -> HF_TOKEN (a Hugging Face token with write access). Then in a cell:
    !git clone -b kaggle-clip-finetune https://github.com/Ritik650/Image-Captioning-using-Deep-Learning.git /root/work/repo
    exec(open("/root/work/repo/kaggle/deploy_bundle.py").read())

The bundle repository is BUNDLE_REPO below, or else the token owner's only model repository whose name contains
"roco" and that holds a system.json. Nothing is uploaded unless the rebuilt system reproduces the evaluated test
score and the exported bundle, run through the app's own Captioner on QUALITY_N test images, scores within
CIDER_TOL of the evaluated system's predictions for the same images (both variants).
"""

import json, os, shutil, subprocess, time
from pathlib import Path

BUNDLE_REPO = os.environ.get("BUNDLE_REPO", "")   # e.g. "<user>/roco-captioner"; empty = detect
BRANCH = "kaggle-clip-finetune"
REPO_URL = "https://github.com/Ritik650/Image-Captioning-using-Deep-Learning.git"
WORK = Path("/root/work")
REPO = WORK / "repo"
OUT = Path("/kaggle/working/outputs")
EXPECTED_TEST_CIDER = 0.5305        # kaggle/run_all.py, ltr_ft_itm on the test split
QUALITY_N, CIDER_TOL = 1000, 0.02  # test images captioned through the bundle; allowed CIDEr shortfall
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


# ## 0. Hugging Face access first, so a missing token fails in seconds rather than after an hour

from kaggle_secrets import UserSecretsClient  # noqa: E402

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
run("pip install -q 'transformers==4.45.0' 'huggingface_hub>=0.24,<1.0' pycocoevalcap lightgbm==4.6.0 'scikit-learn==1.6.1'", "env.log", cwd="/")
from huggingface_hub import HfApi  # noqa: E402

api = HfApi(token=os.environ["HF_TOKEN"])
user = api.whoami()["name"]
if not BUNDLE_REPO:
    cands = [m.id for m in api.list_models(author=user) if "roco" in m.id.lower()]
    cands = [r for r in cands if api.file_exists(r, "system.json")]
    if len(cands) != 1:
        raise SystemExit(f"Found {len(cands)} bundle repositories for {user}: {cands}. Set BUNDLE_REPO and rerun.")
    BUNDLE_REPO = cands[0]
info = api.model_info(BUNDLE_REPO)
deploy = {"repo": BUNDLE_REPO, "user": user, "previous_sha": info.sha}
(OUT / "deploy.json").write_text(json.dumps(deploy, indent=2))
print(f"bundle repository {BUNDLE_REPO} (private={info.private}), current revision {info.sha} "
      "(recorded in outputs/deploy.json; the previous bundle stays downloadable at that revision)", flush=True)

# ## 1. Code, data and the previous run's fine-tuned CLIP and decoders

if not REPO.exists():
    run(f"git clone --depth 1 -b {BRANCH} {REPO_URL} {REPO}", "env.log", cwd="/")
run("git log --oneline -1", "env.log")
if shutil.which("java") is None:
    run("apt-get -qq update && apt-get -qq install -y openjdk-17-jre-headless > /dev/null", "env.log", cwd="/")
import nltk; nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)  # noqa: E401,E702

prev = [p.parent.parent for p in Path("/kaggle/input").rglob("clip-l14-roco/config.json")]
if len(prev) != 1:
    raise SystemExit(f"Attach the run_all.py notebook output as input (found {len(prev)} candidates: {prev}).")
prev = prev[0]
print("previous run outputs:", prev, flush=True)
shutil.copytree(prev / "clip-l14-roco", REPO / "data/models/clip-l14-roco", dirs_exist_ok=True)
for r in ["cdft_ret4", "cdft_plain"]:
    shutil.copytree(prev / "runs" / r, REPO / "runs" / r, dirs_exist_ok=True)
fusion = json.loads((prev / "fusedFT_fusion.json").read_text())
fusion = fusion["parts"] if isinstance(fusion, dict) else fusion  # src/tune_fusion.py writes {"parts": [...], ...}

run("python src/prepare_data.py --workers 4", "prepare_data.log")

# ## 2. Features and retrieval embeddings (fusion weights as chosen on validation in the previous run)

ft = "data/models/clip-l14-roco"
run("python src/extract_features.py --model openai/clip-vit-large-patch14 --out data/features/clip-l14 --batch 128 --workers 4", "features.log")
run(f"python src/extract_features.py --model {ft} --out data/features/clip-ft --batch 128 --workers 4", "features.log")
run("python src/extract_features.py --arch dinov2 --model facebook/dinov2-base --out data/features/dinov2-b14 --batch 128 --workers 4", "features.log")
run("python src/grid_mean_embedding.py --feats data/features/clip-l14", "features.log")
run("python src/grid_mean_embedding.py --feats data/features/clip-ft", "features.log")
run("python src/fuse_embeddings.py --out data/features/fusedB --parts data/features/clip-l14/emb:0.5 "
    "data/features/clip-l14/embp:0.25 data/features/dinov2-b14/embp:0.5", "features.log")
parts = " ".join(f"{p['dir']}/{p['emb']}:{p['weight']}" for p in fusion)
run(f"python src/fuse_embeddings.py --out data/features/fusedFT --parts {parts}", "features.log")
run("python src/build_neighbors.py --feats data/features/fusedFT", "features.log")

# ## 3. Reranker candidates, both rerankers (trained on validation), test scores

run("python src/ltr.py --config configs/ltr_ft.json --build validation test", "ltr_build.log")
run(f"python src/itm_feature.py --model {ft} --img_emb data/features/clip-ft --cache runs/ltr_ft --out_cache runs/ltr_ft_itm", "ltr_build.log")
run("python src/ltr.py --config configs/ltr_ft_itm.json --fit --split test", "ltr_test.log")
run("python src/ltr.py --config configs/ltr_ft_itm.json --keep_runs 0 --name ltr_ft_itm_fast --fit --split test", "ltr_test.log")
best = json.loads((REPO / "results/metrics_test_ltr_ft_itm.json").read_text())["metrics"]
fast = json.loads((REPO / "results/metrics_test_ltr_ft_itm_fast.json").read_text())["metrics"]
for f in ["metrics_test_ltr_ft_itm.json", "metrics_test_ltr_ft_itm_fast.json", "preds_test_ltr_ft_itm.csv",
          "preds_test_ltr_ft_itm_fast.csv"]:
    shutil.copy(REPO / "results" / f, OUT / f)
print(f"test CIDEr best {best['CIDEr']:.4f} (evaluated run: {EXPECTED_TEST_CIDER}), fast {fast['CIDEr']:.4f}", flush=True)
if abs(best["CIDEr"] - EXPECTED_TEST_CIDER) > 0.003:
    raise SystemExit("The rebuilt system does not reproduce the evaluated test score; not deploying.")

# ## 4. Export the bundle and run it through the app's own code

run("python src/export_bundle.py --ltr_config configs/ltr_ft_itm.json --fast_name ltr_ft_itm_fast --out bundle", "export.log")
shutil.copy(REPO / "bundle/system.json", OUT / "system.json")
shutil.copy(REPO / "bundle/README.md", OUT / "bundle_README.md")

PARITY = r'''
import json, resource, sys, time
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, "src")
from captioner import Captioner
from common import load_split
from metrics import coco_metrics

mode = sys.argv[1]
te = load_split("data/roco", "test")
ref = {}
for v, f in (("best", "results/preds_test_ltr_ft_itm.csv"), ("fast", "results/preds_test_ltr_ft_itm_fast.csv")):
    p = pd.read_csv(f, keep_default_na=False)
    ref[v] = dict(zip(p["image_id"], p["prediction"]))
out = {}
if mode == "gpu":  # the bundle's own captions on N evenly spaced test images (batched; the app captions one at a time)
    N, BS = int(sys.argv[2]), 32
    idx = np.linspace(0, len(te) - 1, N).astype(int).tolist()
    refs = [te["norm"][i] for i in idx]
    cap = Captioner("bundle", device="cuda")
    for v in ("best", "fast"):
        t0, preds = time.time(), []
        for b in range(0, len(idx), BS):
            ims = [Image.open("data/roco/" + te["file"][i]) for i in idx[b:b + BS]]
            enc = cap.encode(ims)
            df = cap.caption_radiology(enc, cap.knn(enc, cap.cfg["k"]), v)
            preds += df.loc[df.groupby("q")["score"].idxmax().sort_index(), "cand"].tolist()
        evaluated = [ref[v][te["image_id"][i]] for i in idx]
        mb, me = coco_metrics(refs, preds, meteor=False), coco_metrics(refs, evaluated, meteor=False)
        keys = ("BLEU-4", "ROUGE-L", "CIDEr")
        out[v] = {"n_images": len(idx), "agreement": float(np.mean([a == b for a, b in zip(preds, evaluated)])),
                  "bundle": {k: mb[k] for k in keys}, "evaluated": {k: me[k] for k in keys},
                  "seconds": round(time.time() - t0)}
else:  # CPU, in its own process: the configuration the Streamlit app runs, and its memory
    cap = Captioner("bundle", device="cpu")
    for v in ("fast", "best"):
        t0, same = time.time(), 0
        for i in range(0, len(te), len(te) // 3)[:3]:
            same += cap.caption(Image.open("data/roco/" + te["file"][i]), mode="radiology", variant=v)["caption"] \
                == ref[v][te["image_id"][i]]
        out[f"cpu_{v}_s_per_image"], out[f"cpu_{v}_agree_of_3"] = round((time.time() - t0) / 3, 1), same
    general = cap.caption(Image.open("app/examples/cats.jpg"))
    out["example_cats"] = [general["domain"], general["display"]]
    out["cpu_peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
print("PARITY", json.dumps(out), flush=True)
json.dump(out, open(f"parity_{mode}.json", "w"), indent=2)
'''
(REPO / "parity_check.py").write_text(PARITY)
run(f"python parity_check.py gpu {QUALITY_N}", "parity.log")
run("python parity_check.py cpu", "parity.log")
parity = {**json.loads((REPO / "parity_gpu.json").read_text()), **json.loads((REPO / "parity_cpu.json").read_text())}
(OUT / "parity.json").write_text(json.dumps(parity, indent=2))
short = [v for v in ("best", "fast") if parity[v]["bundle"]["CIDEr"] < parity[v]["evaluated"]["CIDEr"] - CIDER_TOL]
if short:
    shutil.copytree(REPO / "bundle", OUT / "bundle", dirs_exist_ok=True)  # kept for inspection; no rebuild needed
    raise SystemExit(f"The bundle scores more than {CIDER_TOL} CIDEr below the evaluated system for {short}: {parity}; "
                     "not deploying.")

# ## 5. Replace the bundle repository's files (one upload, then delete files the new bundle no longer has)

from huggingface_hub import CommitOperationDelete  # noqa: E402

api.upload_large_folder(repo_id=BUNDLE_REPO, folder_path=str(REPO / "bundle"), repo_type="model",
                        num_workers=4, print_report=False, ignore_patterns=[".cache/**"])
local = {p.relative_to(REPO / "bundle").as_posix() for p in (REPO / "bundle").rglob("*")
         if p.is_file() and ".cache" not in p.parts}
stale = [f for f in api.list_repo_files(BUNDLE_REPO) if f not in local and f != ".gitattributes"]
if stale:
    api.create_commit(BUNDLE_REPO, operations=[CommitOperationDelete(path_in_repo=f) for f in stale],
                      commit_message="Remove files of the previous system")
deploy.update(new_sha=api.model_info(BUNDLE_REPO).sha, removed=stale, test_best=best, test_fast=fast, parity=parity,
              hours=round((time.time() - T0) / 3600, 2))
(OUT / "deploy.json").write_text(json.dumps(deploy, indent=2))
print(f"\nDEPLOYED to {BUNDLE_REPO}: {deploy['previous_sha'][:8]} -> {deploy['new_sha'][:8]}; removed {stale}")
print(f"test best CIDEr {best['CIDEr']:.4f}, fast {fast['CIDEr']:.4f}; parity {parity}")
