"""End-to-end captioning of new images from an exported bundle (see export_bundle.py).

Used by predict.py and the Streamlit app:

    from captioner import Captioner
    cap = Captioner("bundle")                 # radiology system + router (+ BLIP for other photos)
    result = cap.caption(PIL.Image.open(...))

Radiology images go through exactly the evaluated system: frozen CLIP ViT-L/14 + DINOv2 features ->
nearest TRAINING images -> beam search with every decoder in the bundle -> candidates (n-best lists +
retrieved training captions) -> learned reranker. Everything else (photos, drawings, ...) is captioned
by a general-domain model (BLIP-large, pretrained on COCO by Salesforce), because the ROCO decoders
only know radiology vocabulary. A CLIP-based router decides which path an image takes.
"""
import contextlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import Vocab  # noqa: E402
from extract_features import NORM, pad_square  # noqa: E402
from ltr import candidate_frame, score_captions  # noqa: E402
from model import CaptionModel  # noqa: E402
from retrieval import Consensus, RetrievalContext  # noqa: E402


def _to_tensor(im, arch, size=224):
    """Same preprocessing as extract_features.py (images were stored at <=256 px, padded square)."""
    im = im.convert("RGB")
    im.thumbnail((256, 256), Image.BICUBIC)
    im = pad_square(im).resize((size, size), Image.BICUBIC)
    mean, std = NORM[arch]
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
    return (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)


def _quantize(model):
    """int8 dynamic quantisation of every nn.Linear, one layer at a time.

    The model may be loaded in fp16: each Linear is up-cast and quantised on its own, so peak memory
    stays near the fp16 size instead of the fp32 size (matters on small cloud instances).
    """
    from torch.ao.nn.quantized.dynamic import Linear as QLinear
    from torch.ao.quantization import default_dynamic_qconfig

    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if type(child) is torch.nn.Linear:
                child.float()
                child.qconfig = default_dynamic_qconfig
                setattr(mod, name, QLinear.from_float(child))
    return model.float()


def _fp16_storage(model):
    """Keep nn.Linear weights in fp16 (half the memory) but compute in fp32 on CPU.

    Each Linear up-casts its weight for the duration of its own forward call; all other (small)
    parameters are converted to fp32. CPU fp16 matmuls are slow, fp32 compute with fp16-rounded
    weights is fast and reproduces the fp16 GPU features used offline closely.
    """
    import types

    def fwd(self, x):
        return F.linear(x, self.weight.float(), None if self.bias is None else self.bias.float())

    for m in model.modules():
        if type(m) is torch.nn.Linear:
            m.weight.data = m.weight.data.half()
            if m.bias is not None:
                m.bias.data = m.bias.data.half()
            m.forward = types.MethodType(fwd, m)
        else:
            for prm in m.parameters(recurse=False):
                prm.data = prm.data.float()
    for name, buf in model.named_buffers():
        if buf.is_floating_point():
            buf.data = buf.data.float()
    return model


class Captioner:
    def __init__(self, bundle, device=None, int8=None, load_general=False, encoder_dtype=None, low_memory=False):
        """int8: components to quantise to int8 on CPU, a subset of {"encoders", "decoders", "blip"}.
        Default on CPU: BLIP only. The encoders and decoders are not quantised because the reranker's
        features are sensitive to small changes in image similarity and decoder scores; on CPU the
        encoders keep fp16 weights with fp32 compute. low_memory=True does the same for the decoders
        (about 0.4 GB less, ~40% slower)."""
        self.dir = Path(bundle)
        self.cfg = json.loads((self.dir / "system.json").read_text())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if int8 is None:
            int8 = {"blip"}
        elif int8 is True:
            int8 = {"encoders", "decoders", "blip"}
        self.int8 = set(int8 or ()) if self.device.type == "cpu" else set()
        cfg = self.cfg

        from transformers import AutoModel, CLIPVisionModelWithProjection

        # encoders: fp16 on GPU; on CPU fp16 weight storage with fp32 compute (default), or an explicit
        # encoder_dtype (torch.float32 / float16 / bfloat16), or int8 ("encoders" in int8)
        q = "encoders" in self.int8
        cpu_mode = "int8" if q else (encoder_dtype or "fp16-storage")
        dt = torch.float32 if cpu_mode == torch.float32 else torch.float16
        if cpu_mode == torch.bfloat16:
            dt = torch.bfloat16
        self.clip = CLIPVisionModelWithProjection.from_pretrained(self._model_path("clip"), torch_dtype=dt).eval()
        self.dino = AutoModel.from_pretrained(self._model_path("dinov2"), torch_dtype=dt).eval()
        if self.device.type == "cpu":
            if q:
                self.clip, self.dino = _quantize(self.clip), _quantize(self.dino)
            elif cpu_mode == "fp16-storage":
                self.clip, self.dino = _fp16_storage(self.clip), _fp16_storage(self.dino)
        self.clip.to(self.device)
        self.dino.to(self.device)

        self.captions = json.loads((self.dir / "train_captions.json").read_text(encoding="utf-8"))
        self.captions_raw = json.loads((self.dir / "train_captions_raw.json").read_text(encoding="utf-8"))
        self.train_ids = json.loads((self.dir / "train_ids.json").read_text())
        self.train_freq = Counter(self.captions)
        self.raw_of = dict(zip(self.captions, self.captions_raw))  # normalised -> original training caption
        # memory-mapped: the OS pages them in for the similarity search instead of the process holding a copy
        self.emb = {name: np.load(self.dir / f"train_{name}.npy", mmap_mode="r") for name in cfg["embeddings"]}
        self.cons = Consensus(self.captions)

        self.low_memory = low_memory
        self._decoders, self._rankers = {}, {}

        self.router_text = torch.from_numpy(np.load(self.dir / "router_text.npy")).float()
        self.thumbs = None
        if (self.dir / "thumbs_offsets.npy").exists():  # memory-mapped, costs no RAM
            self.thumbs = (np.memmap(self.dir / "thumbs.bin", dtype=np.uint8, mode="r"),
                           np.load(self.dir / "thumbs_offsets.npy"))
        self.blip = None
        if load_general:
            self.load_general()

    # ------------------------------------------------------------------ lazily loaded parts
    def decoder(self, i):
        """(model, vocab, spec, retrieval context) of decoder i, loaded on first use."""
        if i not in self._decoders:
            d = self.cfg["decoders"][i]
            ck = torch.load(self.dir / d["file"], map_location="cpu", weights_only=True)
            m = CaptionModel(**d["cfg"]).eval()
            if self.device.type == "cpu" and self.low_memory and "decoders" not in self.int8:
                m = _fp16_storage(m.half())  # fp16 weights (as stored), fp32 compute
            m.load_state_dict(ck)
            m.head.weight = m.tok.weight  # keep the tied embedding / output weight
            del ck
            if "decoders" in self.int8:
                m = _quantize(m.float())
            m.to(self.device)
            vocab = Vocab(d["vocab"])
            ctx = RetrievalContext(vocab, self.captions, self.dir, m.n_ret, d["cfg"]["ret_len"]) if m.n_ret else None
            self._decoders[i] = (m, vocab, d, ctx)
        return self._decoders[i]

    def ranker(self, variant):
        if variant not in self._rankers:
            import lightgbm as lgb

            self._rankers[variant] = lgb.Booster(model_file=str(self.dir / self.cfg["variants"][variant]["ltr"]))
        return self._rankers[variant]

    @property
    def variants(self):
        return list(self.cfg["variants"])

    # ------------------------------------------------------------------ helpers
    def thumbnail(self, train_index):
        """128 px thumbnail of a training image (PIL), or None if the bundle has no thumbnails."""
        if self.thumbs is None:
            return None
        import io

        data, off = self.thumbs
        return Image.open(io.BytesIO(data[off[train_index]:off[train_index + 1]].tobytes()))

    def _model_path(self, key):
        local = self.dir / "models" / key
        return str(local) if local.exists() else self.cfg["models"][key]["id"]

    def load_general(self):
        if self.blip is None:
            from transformers import BlipForConditionalGeneration, BlipProcessor

            m = self.cfg["models"]["blip"]
            path = self._model_path("blip")
            kw = {} if Path(path).exists() else {"revision": m.get("revision")}
            proc = BlipProcessor.from_pretrained(path, **kw)
            q = "blip" in self.int8
            dt = torch.float16 if (self.device.type == "cuda" or q) else torch.float32
            model = BlipForConditionalGeneration.from_pretrained(path, torch_dtype=dt, **kw).eval()
            if q:
                model = _quantize(model)
            self.blip = (proc, model.to(self.device))
        return self.blip

    @torch.no_grad()
    def encode(self, images):
        """CLIP / DINOv2 grid tokens and retrieval embeddings for a list of PIL images."""
        g = self.cfg["grid"]
        out = {}
        for arch, enc in (("clip", self.clip), ("dinov2", self.dino)):
            dt = (enc.vision_model.embeddings.patch_embedding if arch == "clip" else enc.embeddings.patch_embeddings.projection).weight.dtype
            x = torch.stack([_to_tensor(im, arch) for im in images]).to(self.device, dt)
            o = enc(pixel_values=x, output_hidden_states=True)
            h = o.hidden_states[-2] if arch == "clip" else o.last_hidden_state
            cls, patches = h[:, :1].float(), h[:, 1:].float()
            side, D = int(patches.shape[1] ** 0.5), h.shape[-1]
            p = F.adaptive_avg_pool2d(patches.transpose(1, 2).reshape(-1, D, side, side), g).flatten(2).transpose(1, 2)
            # features were stored in fp16, so round the same way
            out[f"{arch}_grid"] = torch.cat([cls, p], 1).half().float().cpu()
            e = o.image_embeds if arch == "clip" else o.pooler_output
            out[f"{arch}_emb"] = F.normalize(e.float(), dim=-1).cpu()
            out[f"{arch}_embp"] = F.normalize(patches.mean(1), dim=-1).cpu()
        return out

    def knn(self, enc, k):
        """Nearest TRAINING images for every retrieval embedding defined in the bundle."""
        nn = {}
        for name, parts in self.cfg["retrieval"].items():
            tot = sum(w for _, w in parts)
            sims = 0
            for part, w in parts:
                q, T = enc[part].float().numpy(), self.emb[part]
                sims = sims + (w / tot) * np.concatenate(
                    [q @ np.asarray(T[i:i + 16384], dtype=np.float32).T for i in range(0, len(T), 16384)], 1)
            s, i = torch.from_numpy(sims).topk(k, dim=1)
            nn[name] = (s.numpy(), i.numpy())
        return nn

    def route(self, enc, nn):
        """P(radiology): CLIP zero-shot prompts + similarity to the nearest ROCO training image."""
        r = self.cfg["router"]
        p = (100.0 * enc["clip_emb"] @ self.router_text.T).softmax(-1)[:, : r["n_radiology_prompts"]].sum(-1).numpy()
        top1 = nn[r["knn"]][0][:, 0]
        is_rad = (top1 >= r["sim_high"]) | ((top1 >= r["sim_low"]) & (p >= 0.5))
        return is_rad, p, top1

    # ------------------------------------------------------------------ radiology system
    @torch.no_grad()
    def caption_radiology(self, enc, nn, variant="best"):
        cfg = self.cfg
        var = cfg["variants"][variant]
        grids = {a: enc[f"{a}_grid"] for a in ("clip", "dinov2")}
        lists, scorers = [], []
        for m, vocab, d, ctx in (self.decoder(i) for i in var["decoders"]):
            grid = torch.cat([grids[a] for a in d["feats"]], -1)
            ret = None
            if ctx is not None:
                ret = ctx.tokens(torch.from_numpy(nn[d["nn"]][1].astype(np.int64))).to(self.device)
            for beam, alpha in cfg["decodes"]:
                cuda = self.device.type == "cuda"
                amp = torch.autocast("cuda", dtype=torch.bfloat16) if cuda else contextlib.nullcontext()
                with amp:
                    hyps = m.beam_search(grid.to(self.device), ret=ret, beam=beam, alpha=alpha, min_len=1,
                                         no_repeat=cfg["no_repeat"], n_best=cfg["n_best"])
                lists.append([[(vocab.decode(t), s) for t, s in h] for h in hyps])
            ret_fn = (lambda qi, ctx=ctx, d=d: ctx.tokens(torch.from_numpy(nn[d["nn"]][1][qi.numpy()].astype(np.int64)))) \
                if ctx is not None else None
            scorers.append((m, vocab, grid, ret_fn))
        df = candidate_frame(lists, nn, self.captions, self.train_freq, self.cons, cfg)
        q, cands = df["q"].to_numpy(), df["cand"].tolist()
        for ri, (m, vocab, grid, ret_fn) in enumerate(scorers):
            s, mean, unk = score_captions(m, vocab, grid, ret_fn, q, cands)
            df[f"m{ri}_lp_sum"], df[f"m{ri}_lp_mean"], df[f"m{ri}_unk"] = s, mean, unk
        df["score"] = self.ranker(variant).predict(df[var["feature_cols"]].to_numpy(np.float32))
        return df

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def caption(self, image, mode="auto", variant="best", n_neighbours=3, n_alternatives=5):
        """mode: 'auto' | 'radiology' | 'general'; variant: 'best' (all decoders) or 'fast'.
        Returns a dict describing the result."""
        enc = self.encode([image])
        nn = self.knn(enc, self.cfg["k"])
        is_rad, p_rad, top1 = self.route(enc, nn)
        domain = mode if mode != "auto" else ("radiology" if bool(is_rad[0]) else "general")
        res = {"domain": domain, "variant": variant, "p_radiology_prompt": float(p_rad[0]), "top1_train_similarity": float(top1[0]),
               "auto_domain": "radiology" if bool(is_rad[0]) else "general"}
        sims, idxs = nn[self.cfg["display_knn"]]
        res["neighbours"] = [{"train_index": int(j), "image_id": self.train_ids[j], "similarity": float(s),
                              "caption": self.captions_raw[j]} for s, j in zip(sims[0, :n_neighbours], idxs[0, :n_neighbours])]
        if domain == "radiology":
            df = self.caption_radiology(enc, nn, variant).sort_values("score", ascending=False)
            gen = df["gen"].to_numpy()
            res["caption"] = df["cand"].iloc[0]  # normalised text, as evaluated
            res["source"] = "generated" if gen[0] else "retrieved"
            res["candidates"] = [{"caption": c, "display": c if g else self.raw_of.get(c, c), "score": float(s),
                                  "source": "generated" if g else "retrieved"}
                                 for c, s, g in zip(df["cand"][:n_alternatives + 1], df["score"][:n_alternatives + 1],
                                                    gen[:n_alternatives + 1])]
            res["display"] = res["candidates"][0]["display"]
        else:
            proc, model = self.load_general()
            prompt = self.cfg["models"]["blip"]["prompt"]
            inp = proc(images=image.convert("RGB"), text=prompt, return_tensors="pt").to(self.device)
            ids = model.generate(**inp, num_beams=3, max_new_tokens=30, min_length=5)
            text = proc.decode(ids[0], skip_special_tokens=True).strip()
            if text.lower().startswith(prompt):
                text = text[len(prompt):].strip()
            res["caption"], res["display"], res["source"], res["candidates"] = text, text, "general", []
        return res
