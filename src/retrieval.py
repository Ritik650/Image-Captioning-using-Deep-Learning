"""Nearest-neighbour caption retrieval and consensus scoring (training data only).

* knn(): for each query image, the k most similar TRAINING images by CLIP embedding.
* Consensus: captions are embedded as L2-normalised TF-IDF vectors over 1-4-grams
  (a CIDEr-like representation fitted on the training captions). A candidate caption is
  scored by its similarity-weighted agreement with the neighbours' captions.
  - retrieval baseline: candidates = the neighbours' own captions (Devlin et al., 2015)
  - reranking: candidates = the decoder's n-best beam hypotheses (MBR-style decoding)
"""
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from common import PAD, UNK


class RetrievalContext:
    """Token ids of the n_ret nearest TRAINING captions for each image (decoder memory input)."""

    def __init__(self, vocab, train_captions, feats_dir, n_ret, ret_len):
        tab = np.full((len(train_captions), ret_len), PAD, dtype=np.int64)
        for i, c in enumerate(train_captions):
            ids = [vocab.stoi.get(w, UNK) for w in c.split()][:ret_len]
            tab[i, : len(ids)] = ids
        self.tab = torch.from_numpy(tab)
        self.feats_dir, self.n_ret = Path(feats_dir), n_ret
        self._nn = {}

    def neighbours(self, split):
        if split not in self._nn:
            nn = np.load(self.feats_dir / f"{split}_nn.npy")[:, : self.n_ret]
            self._nn[split] = torch.from_numpy(nn.astype(np.int64))
        return self._nn[split]

    def tokens(self, nn_idx):
        """nn_idx: (B, n_ret) train indices -> (B, n_ret, L) token ids, trimmed to the longest."""
        r = self.tab[torch.as_tensor(nn_idx)[:, : self.n_ret]]
        L = max(1, int((r != PAD).sum(-1).max()))
        return r[:, :, :L]

    def get(self, split, idx):
        return self.tokens(self.neighbours(split)[idx])


def knn(query_emb, train_emb, k, exclude_self=False, bs=1024, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if device == "cuda" else torch.float32
    tr = torch.from_numpy(np.asarray(train_emb)).to(device, dt)
    sims, idxs = [], []
    for i in range(0, len(query_emb), bs):
        q = torch.from_numpy(np.asarray(query_emb[i:i + bs])).to(device, dt)
        s = q @ tr.T
        if exclude_self:  # leave-one-out when the query set IS the training set
            s[torch.arange(len(q)), torch.arange(i, i + len(q))] = -1
        v, j = s.float().topk(k, dim=1)
        sims.append(v.cpu().numpy())
        idxs.append(j.cpu().numpy())
    return np.concatenate(sims), np.concatenate(idxs)


class Consensus:
    def __init__(self, train_captions, ngram=4):
        self.vec = TfidfVectorizer(ngram_range=(1, ngram), token_pattern=r"\S+", sublinear_tf=True,
                                   min_df=2, dtype=np.float32)
        self.train_mat = self.vec.fit_transform(train_captions)  # rows are L2-normalised

    def embed(self, captions):
        return self.vec.transform(captions)

    @staticmethod
    def weights(sims, temp):
        w = np.exp((sims - sims.max(1, keepdims=True)) / temp)
        return w / w.sum(1, keepdims=True)

    def retrieve(self, sims, idxs, train_captions, temp=0.05):
        """Pick, for each query, the neighbour caption with the highest weighted consensus."""
        w = self.weights(sims, temp)
        out = []
        for q in range(len(idxs)):
            M = self.train_mat[idxs[q]]
            C = (M @ M.T).toarray()
            np.fill_diagonal(C, 0.0)
            score = C @ w[q]
            out.append(train_captions[idxs[q][int(score.argmax())]])
        return out

    def score_candidates(self, cands, sims_q, idxs_q, temp=0.05):
        """Consensus score of each candidate string against one query's neighbours."""
        w = self.weights(sims_q[None], temp)[0]
        C = (self.embed(cands) @ self.train_mat[idxs_q].T).toarray()
        return C @ w
