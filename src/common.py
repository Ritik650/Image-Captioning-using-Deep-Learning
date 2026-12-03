"""Text normalisation, vocabulary and dataset helpers shared by all scripts."""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

_URL = re.compile(r"https?://\S+|www\.\S+")
_NON_WORD = re.compile(r"[^a-z0-9\-\s]")


def normalize(text: str) -> str:
    """COCO-style caption normalisation used for BOTH training targets and references.

    lower-case, ASCII-fold, drop URLs and punctuation (hyphenated words such as
    "x-ray" or "t2-weighted" are kept as one token). No stemming and no stop-word
    removal, so scores are comparable with standard captioning results.
    """
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = _URL.sub(" ", text.lower())
    text = _NON_WORD.sub(" ", text)
    toks = (t.strip("-") for t in text.split())
    return " ".join(t for t in toks if t)


# Function words that are common in the French, Spanish, Portuguese, German and Italian captions of ROCO but are
# not English words (or are very rare in English captions). Text is assumed normalised (see normalize()).
_NON_EN = set("""
de le la les des du une et est avec dans sur pour par au aux ou qui montrant montre l d
el los las del y con en una que se muestra muestran
o os da do das dos com em um uma mostrando
der die das und mit von im ist ein eine zeigt
il lo gli di della delle dei che si
""".split())
_EN = set("""
the of and with in on at to for from by is are was were an this that which showing shows demonstrating revealing
arrow arrows image images after before left right
""".split())


def is_english(text: str) -> bool:
    """Heuristic language check for a normalised caption: False only when non-English function words clearly
    outnumber English ones (at least two). Short captions without function words count as English."""
    toks = text.split()
    non = sum(t in _NON_EN and not (t == "et" and nxt == "al") for t, nxt in zip(toks, toks[1:] + [""]))
    en = sum(t in _EN for t in toks)
    return not (non >= 2 and non > en)


def amp_dtype():
    """Autocast dtype: bfloat16 on GPUs that support it natively (Ampere+), float16 otherwise.

    Free cloud GPUs (Kaggle T4 / P100, Colab T4) have no native bfloat16, so they run in float16;
    train.py then adds a GradScaler. On the original RTX 3050 this still returns bfloat16.
    """
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_split(data_dir, split):
    df = pd.read_csv(Path(data_dir) / f"{split}.csv", keep_default_na=False)
    df["norm"] = df["caption"].map(normalize)
    return df


class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, captions, min_freq=5):
        cnt = Counter(w for c in captions for w in c.split())
        words = sorted((w for w, n in cnt.items() if n >= min_freq), key=lambda w: (-cnt[w], w))
        return cls(SPECIALS + words)

    def __len__(self):
        return len(self.itos)

    def encode(self, caption, max_len):
        ids = [self.stoi.get(w, UNK) for w in caption.split()][: max_len - 2]
        return [BOS] + ids + [EOS]

    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i in (PAD, BOS):
                continue
            out.append(self.itos[i])
        return " ".join(out)

    def save(self, path):
        Path(path).write_text(json.dumps(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


class Grid:
    """Grid features of one split (CLS + pooled patch tokens per image, see extract_features.py).

    `dirs` is one feature directory or a list of them; several are concatenated per token along the
    feature axis (e.g. CLIP 1024-d + DINOv2 1024-d -> 2048-d), which works because every encoder
    uses the same padded 224 px input and the same 4x4 pooling grid.
    """

    def __init__(self, dirs, split):
        dirs = [dirs] if isinstance(dirs, (str, Path)) else list(dirs)
        self.parts = [torch.from_numpy(np.ascontiguousarray(np.load(Path(d) / f"{split}_grid.npy", mmap_mode="r")))
                      for d in dirs]
        self.shape = (len(self.parts[0]), self.parts[0].shape[1], sum(t.shape[2] for t in self.parts))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        if len(self.parts) == 1:
            return self.parts[0][idx]
        return torch.cat([t[idx] for t in self.parts], -1)


def run_features(run):
    """(feature dirs, neighbour dir) recorded in a training run's args.json."""
    a = json.loads((Path(run) / "args.json").read_text())
    feats = a["feats"]
    first = feats if isinstance(feats, str) else feats[0]
    return feats, a.get("nn_dir") or first
