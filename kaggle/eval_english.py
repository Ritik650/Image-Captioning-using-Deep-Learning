"""Kaggle: measure "prefer English captions" on the deployed bundle and switch it on if it costs little.

Some ROCO captions are French, Spanish, Portuguese or German, and the system can choose one of them as its caption.
This run captions every test image through the bundle the Streamlit app downloads (the app's own Captioner code)
and scores two selection rules on the full test set with the standard COCO toolkit:
  top      the reranker's top candidate (what the app shows today)
  english  the top-scored English candidate (common.is_english), falling back to the top candidate
If, for both variants, "english" scores at least MAX_CIDER_DROP below "top" at worst, the bundle's system.json gets
prefer_english = true and test metrics measured from the bundle's own captions under that rule (only system.json
changes). Otherwise nothing is uploaded.

Notebook settings: GPU T4 x2, Internet on, Add-ons -> Secrets -> HF_TOKEN (write access). Then in a cell:
    !git clone -b kaggle-clip-finetune https://github.com/Ritik650/Image-Captioning-using-Deep-Learning.git /root/work/repo
    exec(open("/root/work/repo/kaggle/eval_english.py").read())
"""

import json, os, shutil, subprocess, time
from pathlib import Path

BUNDLE_REPO = os.environ.get("BUNDLE_REPO", "")   # empty = the token owner's only "roco" repo with a system.json
REPO = Path("/root/work/repo")
OUT = Path("/kaggle/working/outputs")
MAX_CIDER_DROP = 0.01
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def run(cmd, log, cwd=None):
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
    if p.returncode:
        raise RuntimeError(f"failed ({p.returncode}): {cmd}  -> see outputs/logs/{log}")


from kaggle_secrets import UserSecretsClient  # noqa: E402

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
run("pip install -q 'transformers==4.45.0' 'huggingface_hub>=0.24,<1.0' pycocoevalcap lightgbm==4.6.0 'scikit-learn==1.6.1'", "env.log", cwd="/")
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

api = HfApi(token=os.environ["HF_TOKEN"])
user = api.whoami()["name"]
if not BUNDLE_REPO:
    cands = [m.id for m in api.list_models(author=user) if "roco" in m.id.lower()]
    cands = [r for r in cands if api.file_exists(r, "system.json")]
    if len(cands) != 1:
        raise SystemExit(f"Found {len(cands)} bundle repositories for {user}: {cands}. Set BUNDLE_REPO and rerun.")
    BUNDLE_REPO = cands[0]
sha = api.model_info(BUNDLE_REPO).sha
print(f"bundle repository {BUNDLE_REPO}, evaluating revision {sha}", flush=True)

run("git log --oneline -1", "env.log")
if shutil.which("java") is None:
    run("apt-get -qq update && apt-get -qq install -y openjdk-17-jre-headless > /dev/null", "env.log", cwd="/")
import nltk; nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)  # noqa: E401,E702
run("python src/prepare_data.py --splits test --workers 4", "prepare_data.log")
snapshot_download(BUNDLE_REPO, revision=sha, local_dir=str(REPO / "bundle"), token=os.environ["HF_TOKEN"])

EVAL = r'''
import json, sys, time
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, "src")
from captioner import Captioner
from common import is_english, load_split
from metrics import coco_metrics

te = load_split("data/roco", "test")
refs = list(te["norm"])
cap = Captioner("bundle", device="cuda")
picks = {v: {"top": [], "english": []} for v in ("best", "fast")}
BS, t0 = 32, time.time()
for b in range(0, len(te), BS):
    ims = [Image.open("data/roco/" + f) for f in te["file"][b:b + BS]]
    enc = cap.encode(ims)
    nn = cap.knn(enc, cap.cfg["k"])
    for v in picks:
        df = cap.caption_radiology(enc, nn, v).sort_values("score", ascending=False, kind="stable")
        df["en"] = [is_english(c) for c in df["cand"]]
        for q in range(len(ims)):
            d = df[df["q"] == q]
            picks[v]["top"].append(d["cand"].iloc[0])
            e = d[d["en"]]
            picks[v]["english"].append((e if len(e) else d)["cand"].iloc[0])
    if b % (BS * 40) == 0:
        print(f"{b + len(ims)}/{len(te)} images, {time.time() - t0:.0f}s", flush=True)

ref_en = np.array([is_english(r) for r in refs])
out = {"n_images": len(te), "ref_non_english": float(1 - ref_en.mean()), "variants": {}, "examples": []}
for v, p in picks.items():
    top_en = np.array([is_english(c) for c in p["top"]])
    r = {"top_non_english": float(1 - top_en.mean()),
         "changed": float(np.mean([a != b for a, b in zip(p["top"], p["english"])]))}
    for rule in ("top", "english"):
        r[rule] = coco_metrics(refs, p[rule])
        r[rule + "_english_refs"] = coco_metrics([x for x, k in zip(refs, ref_en) if k],
                                                 [x for x, k in zip(p[rule], ref_en) if k], meteor=False)
    out["variants"][v] = r
    print(v, json.dumps(r), flush=True)
    pd.DataFrame({"image_id": te["image_id"], "reference": refs, "top": p["top"], "english": p["english"]}).to_csv(
        f"preds_test_bundle_{v}.csv", index=False)
changed = [i for i, (a, b) in enumerate(zip(picks["fast"]["top"], picks["fast"]["english"])) if a != b]
out["examples"] = [{"image_id": te["image_id"][i], "top": picks["fast"]["top"][i],
                    "english": picks["fast"]["english"][i], "reference": refs[i]} for i in changed[::max(1, len(changed) // 15)][:15]]
json.dump(out, open("eval_english.json", "w"), indent=2)
print("EVAL", json.dumps({k: v for k, v in out.items() if k != "examples"}), flush=True)
'''
(REPO / "eval_english_run.py").write_text(EVAL)
run("python eval_english_run.py", "eval.log")
res = json.loads((REPO / "eval_english.json").read_text())
for f in ["eval_english.json", "preds_test_bundle_best.csv", "preds_test_bundle_fast.csv"]:
    shutil.copy(REPO / f, OUT / f)

drops = {v: r["top"]["CIDEr"] - r["english"]["CIDEr"] for v, r in res["variants"].items()}
print(f"\nCIDEr cost of preferring English (top - english): {drops}; references non-English: "
      f"{res['ref_non_english']:.3f}", flush=True)
if max(drops.values()) > MAX_CIDER_DROP:
    raise SystemExit(f"Preferring English costs more than {MAX_CIDER_DROP} CIDEr ({drops}); system.json unchanged.")

system = json.loads((REPO / "bundle/system.json").read_text())
system["prefer_english"] = True
for v, r in res["variants"].items():
    system["variants"][v]["test_metrics"] = r["english"]
    system["variants"][v]["test_metrics_source"] = (
        f"captions produced by this bundle (Captioner, prefer_english) on all {res['n_images']} test images")
(OUT / "system.json").write_text(json.dumps(system, indent=2))
api.upload_file(path_or_fileobj=str(OUT / "system.json"), path_in_repo="system.json", repo_id=BUNDLE_REPO,
                repo_type="model", commit_message="Prefer English captions; test metrics measured from the bundle",
                parent_commit=sha)
new_sha = api.model_info(BUNDLE_REPO).sha
(OUT / "deploy.json").write_text(json.dumps({"repo": BUNDLE_REPO, "previous_sha": sha, "new_sha": new_sha,
                                             "drops": drops}, indent=2))
print(f"\nUPDATED system.json in {BUNDLE_REPO}: {sha[:8]} -> {new_sha[:8]}; "
      f"fast {res['variants']['fast']['english']['CIDEr']:.4f}, best {res['variants']['best']['english']['CIDEr']:.4f}")
