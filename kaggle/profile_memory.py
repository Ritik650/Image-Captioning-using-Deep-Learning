"""Kaggle: memory profile of the Streamlit app's captioning code with the deployed bundle (CPU only).

Streamlit Community Cloud gives an app about 2.7 GB of memory. This runs the app's Captioner on CPU through the
sequence that crashed the app (fast radiology, best radiology, a general photo, radiology again) and records the
peak and steady private memory (USS) and RSS after each step, for a few configurations, each in its own process.

Notebook settings: Internet on, Add-ons -> Secrets -> HF_TOKEN (read access is enough). Then in a cell:
    !git clone -b app-memory-profile https://github.com/Ritik650/Image-Captioning-using-Deep-Learning.git /root/work/repo
    exec(open("/root/work/repo/kaggle/profile_memory.py").read())
"""

import json, os, subprocess, sys
from pathlib import Path

REPO = Path("/root/work/repo")
OUT = Path("/kaggle/working/outputs")
OUT.mkdir(parents=True, exist_ok=True)

from kaggle_secrets import UserSecretsClient  # noqa: E402

os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
subprocess.run("pip install -q 'transformers==4.45.0' 'huggingface_hub>=0.24,<1.0' lightgbm==4.6.0 'scikit-learn==1.6.1' psutil",
               shell=True, check=True)
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

api = HfApi(token=os.environ["HF_TOKEN"])
user = api.whoami()["name"]
repos = [m.id for m in api.list_models(author=user) if "roco" in m.id.lower()]
repos = [r for r in repos if api.file_exists(r, "system.json")]
assert len(repos) == 1, repos
sha = api.model_info(repos[0]).sha
print(f"bundle {repos[0]} @ {sha}", flush=True)
snapshot_download(repos[0], revision=sha, local_dir=str(REPO / "bundle"), token=os.environ["HF_TOKEN"])
subprocess.run("git log --oneline -1", shell=True, cwd=REPO)

CHILD = r'''
import ctypes, gc, json, sys, threading, time
import psutil, torch
from PIL import Image
sys.path.insert(0, "src")
torch.set_num_threads(2)
import captioner
from captioner import Captioner

config = sys.argv[1]
proc = psutil.Process()
mb = lambda x: round(x / 2**20)
state = {"uss": 0, "rss": 0, "anon": 0, "stop": False}

def anon_bytes():  # anonymous memory only: what the kernel cannot drop under memory pressure
    for line in open("/proc/self/smaps_rollup"):
        if line.startswith("Anonymous:"):
            return int(line.split()[1]) * 1024
    return 0

def sample():
    while not state["stop"]:
        f = proc.memory_full_info()
        state["uss"], state["rss"] = max(state["uss"], f.uss), max(state["rss"], f.rss)
        state["anon"] = max(state["anon"], anon_bytes())
        time.sleep(0.05)

if config == "old_quantize":  # the quantisation loop before the fix, for reference
    from torch.ao.nn.quantized.dynamic import Linear as QLinear
    from torch.ao.quantization import default_dynamic_qconfig
    def old_q(model):
        for mod in list(model.modules()):
            for name, child in list(mod.named_children()):
                if type(child) is torch.nn.Linear:
                    child.float(); child.qconfig = default_dynamic_qconfig
                    setattr(mod, name, QLinear.from_float(child))
        return model.float()
    captioner._quantize = old_q

if config == "drop_mmap":  # also unmap the training embeddings before loading the general-photo model
    import numpy as np
    _orig_release = Captioner.release
    def _release(self, part):
        if part == "radiology":
            self.emb = {n: np.load(self.dir / f"train_{n}.npy", mmap_mode="r") for n in self.cfg["embeddings"]}
        _orig_release(self, part)
    Captioner.release = _release

ex = {e["label"]: e["file"] for e in json.load(open("app/examples/examples.json"))}
chest = Image.open("app/examples/" + ex["Chest radiograph"])
cats = Image.open("app/examples/" + ex["Photo: cats"])
threading.Thread(target=sample, daemon=True).start()
steps = []

def step(name, fn):
    state["uss"] = state["rss"] = state["anon"] = 0
    t0 = time.time()
    out = fn()
    gc.collect()
    time.sleep(0.3)
    f = proc.memory_full_info()
    steps.append({"step": name, "peak_anon_mb": mb(state["anon"]), "end_anon_mb": mb(anon_bytes()),
                  "peak_uss_mb": mb(state["uss"]), "peak_rss_mb": mb(state["rss"]),
                  "end_uss_mb": mb(f.uss), "end_rss_mb": mb(f.rss), "seconds": round(time.time() - t0, 1),
                  "caption": out})
    print(json.dumps(steps[-1]), flush=True)

holder = {}
def init():
    holder["cap"] = Captioner("bundle", device="cpu", swap_heads=(config != "no_swap"))
    if config == "blip_base":
        cap = holder["cap"]
        cap.cfg["models"]["blip"] = dict(cap.cfg["models"]["blip"], id="Salesforce/blip-image-captioning-base",
                                         revision="main")
        orig = cap._model_path
        cap._model_path = lambda key: "Salesforce/blip-image-captioning-base" if key == "blip" else orig(key)
    return None
step("init (encoders, data)", init)
cap = holder["cap"]
step("fast radiology", lambda: cap.caption(chest, mode="radiology", variant="fast")["caption"])
step("best radiology", lambda: cap.caption(chest, mode="radiology", variant="best")["caption"])
step("general photo", lambda: cap.caption(cats, mode="general")["caption"])
step("fast radiology again", lambda: cap.caption(chest, mode="radiology", variant="fast")["caption"])
print("PROFILE " + json.dumps({"config": config, "steps": steps}), flush=True)
'''
(REPO / "profile_child.py").write_text(CHILD)
# download both BLIP models once, outside the measured processes
subprocess.run([sys.executable, "-c", "from transformers import BlipProcessor, BlipForConditionalGeneration as B\n"
                "for m in ['Salesforce/blip-image-captioning-large', 'Salesforce/blip-image-captioning-base']:\n"
                "    BlipProcessor.from_pretrained(m); B.from_pretrained(m)"], check=True)
results = []
for config in ["swap_fixed", "drop_mmap", "old_quantize"]:
    print(f"\n=== {config}", flush=True)
    p = subprocess.run([sys.executable, "profile_child.py", config], cwd=REPO, capture_output=True, text=True)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("PROFILE ")]
    print("\n".join(ln for ln in p.stdout.splitlines() if ln.startswith("{")), flush=True)
    if lines:
        results.append(json.loads(lines[-1][8:]))
    else:
        print("FAILED", config, p.stderr[-2000:], flush=True)
(OUT / "profile.json").write_text(json.dumps(results, indent=2))
print("\nSUMMARY (MB: peak anonymous / peak private / peak RSS per step)")
for r in results:
    print(r["config"], " | ".join(f"{s['step']}: {s['peak_anon_mb']}/{s['peak_uss_mb']}/{s['peak_rss_mb']}" for s in r["steps"]))
