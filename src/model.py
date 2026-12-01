"""Transformer captioning model over frozen CLIP grid features, with KV-cached beam search.

Optionally retrieval-augmented: the encoder memory is the CLIP visual tokens concatenated with
the token embeddings of the captions of the n_ret most similar TRAINING images (SmallCap-style,
Ramos et al. 2023). Training queries never see their own caption (leave-one-out retrieval).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import BOS, EOS, PAD, UNK


class Attention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dh, self.p = heads, d // heads, dropout
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def _split(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dh).transpose(1, 2)

    def forward(self, x, ctx=None, causal=False, cache=None, key=None, mask=None):
        """Self-attention when ctx is None, cross-attention otherwise.

        cache: dict used during incremental decoding. For self-attention new keys/values are
        appended; for cross-attention the projected memory is computed once and reused.
        mask: optional bool tensor broadcastable to (B, H, Tq, Tk); True = may attend.
        """
        q = self._split(self.q(x))
        if cache is not None and key in cache and ctx is not None:
            k, v = cache[key]
        else:
            k, v = self.kv(x if ctx is None else ctx).chunk(2, dim=-1)
            k, v = self._split(k), self._split(v)
            if cache is not None:
                if ctx is None and key in cache:
                    pk, pv = cache[key]
                    k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
                cache[key] = (k, v)
        drop = self.p if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop,
                                           is_causal=causal and q.shape[2] > 1)
        B, H, T, Dh = y.shape
        return self.o(y.transpose(1, 2).reshape(B, T, H * Dh))


class FFN(nn.Sequential):
    def __init__(self, d, ff, dropout):
        super().__init__(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))


class EncoderBlock(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn, self.ffn, self.drop = Attention(d, heads, dropout), FFN(d, ff, dropout), nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.ln1(x), mask=mask))
        return x + self.drop(self.ffn(self.ln2(x)))


class DecoderBlock(nn.Module):
    def __init__(self, d, heads, ff, dropout, idx):
        super().__init__()
        self.idx = idx
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = Attention(d, heads, dropout)
        self.cross_attn = Attention(d, heads, dropout)
        self.ffn, self.drop = FFN(d, ff, dropout), nn.Dropout(dropout)

    def forward(self, x, mem, mem_mask=None, cache=None):
        x = x + self.drop(self.self_attn(self.ln1(x), causal=True, cache=cache, key=f"s{self.idx}"))
        x = x + self.drop(self.cross_attn(self.ln2(x), ctx=mem, cache=cache, key=f"c{self.idx}", mask=mem_mask))
        return x + self.drop(self.ffn(self.ln3(x)))


class CaptionModel(nn.Module):
    def __init__(self, vocab_size, feat_dim=1024, n_vis=17, d=512, heads=8, enc_layers=2, dec_layers=6,
                 ff=2048, dropout=0.1, max_len=64, vis_drop=0.0, n_ret=0, ret_len=0, ret_drop=0.0):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, feat_dim=feat_dim, n_vis=n_vis, d=d, heads=heads,
                        enc_layers=enc_layers, dec_layers=dec_layers, ff=ff, dropout=dropout,
                        max_len=max_len, vis_drop=vis_drop, n_ret=n_ret, ret_len=ret_len, ret_drop=ret_drop)
        self.max_len, self.vis_drop, self.n_vis = max_len, vis_drop, n_vis
        self.n_ret, self.ret_drop = n_ret, ret_drop
        self.vis_in = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        self.vis_pos = nn.Parameter(torch.zeros(1, n_vis, d))
        self.enc = nn.ModuleList(EncoderBlock(d, heads, ff, dropout) for _ in range(enc_layers))
        self.enc_ln = nn.LayerNorm(d)
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_len, d)
        if n_ret:
            self.ret_pos = nn.Embedding(ret_len, d)
            self.ret_rank = nn.Embedding(n_ret, d)
            self.type_emb = nn.Embedding(2, d)  # 0 = visual token, 1 = retrieved-caption token
        self.dec = nn.ModuleList(DecoderBlock(d, heads, ff, dropout, i) for i in range(dec_layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.drop = nn.Dropout(dropout)
        self.apply(self._init)
        nn.init.normal_(self.vis_pos, std=0.02)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def encode(self, feats, ret=None):
        """feats: (B, n_vis, feat_dim); ret: (B, n_ret, ret_len) token ids or None.
        Returns (memory, memory_mask or None)."""
        x = self.vis_in(feats.float())
        if self.training and self.vis_drop > 0:  # drop whole visual tokens (feature-level augmentation)
            keep = (torch.rand(x.shape[:2], device=x.device) > self.vis_drop).unsqueeze(-1)
            x = x * keep
        x = x + self.vis_pos
        mask = None
        if self.n_ret:
            B, R, L = ret.shape
            dev = ret.device
            r = (self.tok(ret) + self.ret_pos(torch.arange(L, device=dev))[None, None]
                 + self.ret_rank(torch.arange(R, device=dev))[None, :, None])
            keep_r = ret != PAD
            if self.training and self.ret_drop > 0:  # drop whole retrieved captions
                keep_r = keep_r & (torch.rand(B, R, 1, device=dev) >= self.ret_drop)
            x = torch.cat([x + self.type_emb.weight[0], r.reshape(B, R * L, -1) + self.type_emb.weight[1]], 1)
            keep = torch.cat([torch.ones(B, self.n_vis, dtype=torch.bool, device=dev), keep_r.reshape(B, R * L)], 1)
            mask = keep[:, None, None, :]
        x = self.drop(x)
        for blk in self.enc:
            x = blk(x, mask)
        return self.enc_ln(x), mask

    def decode(self, mem, tokens, cache=None, start=0, mem_mask=None):
        pos = torch.arange(start, start + tokens.shape[1], device=tokens.device)
        x = self.drop(self.tok(tokens) + self.pos(pos))
        for blk in self.dec:
            x = blk(x, mem, mem_mask, cache)
        return self.head(self.ln(x))

    def forward(self, feats, tokens, ret=None):
        mem, mask = self.encode(feats, ret)
        return self.decode(mem, tokens, mem_mask=mask)

    # ------------------------------------------------------------------ inference
    @staticmethod
    def _reorder(cache, idx):
        for k, (a, b) in cache.items():
            if k.startswith("s"):
                cache[k] = (a.index_select(0, idx), b.index_select(0, idx))

    @staticmethod
    def _expand(t, n):
        return None if t is None else t.repeat_interleave(n, 0)

    @torch.no_grad()
    def sample(self, feats, ret=None, n=5, max_len=None, temperature=1.0):
        """Draw n multinomial samples per image (for SCST). Returns (B*n, T) token ids incl. BOS,
        with PAD after EOS."""
        max_len = min(max_len or self.max_len, self.max_len)
        mem, mask = self.encode(feats, ret)
        mem, mask = self._expand(mem, n), self._expand(mask, n)
        N, dev = mem.shape[0], mem.device
        seqs = torch.full((N, 1), BOS, dtype=torch.long, device=dev)
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        cache = {}
        for t in range(1, max_len):
            logits = self.decode(mem, seqs[:, -1:], cache=cache, start=t - 1, mem_mask=mask)[:, -1].float()
            logits[:, [PAD, BOS, UNK]] = float("-inf")
            if t == max_len - 1:
                nxt = torch.full((N,), EOS, dtype=torch.long, device=dev)
            else:
                nxt = torch.multinomial(F.softmax(logits / temperature, -1), 1).squeeze(1)
            nxt = torch.where(alive, nxt, torch.full_like(nxt, PAD))
            seqs = torch.cat([seqs, nxt[:, None]], 1)
            alive &= nxt != EOS
            if not bool(alive.any()):
                break
        return seqs

    @torch.no_grad()
    def beam_search(self, feats, ret=None, beam=3, max_len=None, alpha=1.0, min_len=1, no_repeat=3, n_best=1):
        """Batched beam search with GNMT length penalty and n-gram blocking.

        Returns, for every image, a list of up to n_best (token_list, normalised_score).
        """
        max_len = min(max_len or self.max_len, self.max_len)
        dev, B, K = feats.device, feats.shape[0], beam
        mem, mask = self.encode(feats, ret)
        mem, mask = self._expand(mem, K), self._expand(mask, K)
        seqs = torch.full((B * K, 1), BOS, dtype=torch.long, device=dev)
        scores = torch.zeros(B, K, device=dev)
        scores[:, 1:] = float("-inf")
        cache = {}
        finished = [[] for _ in range(B)]
        done = [False] * B  # host-side bookkeeping (avoids a GPU sync per item)
        done_t = torch.zeros(B, dtype=torch.bool, device=dev)
        ninf = float("-inf")

        def lp(n):
            return ((5.0 + n) / 6.0) ** alpha

        for t in range(1, max_len):
            logits = self.decode(mem, seqs[:, -1:], cache=cache, start=t - 1, mem_mask=mask)[:, -1].float()
            logp = F.log_softmax(logits, -1)
            logp[:, [PAD, BOS, UNK]] = ninf
            if t < min_len:
                logp[:, EOS] = ninf
            n = no_repeat
            if n and seqs.shape[1] >= n:
                win = seqs.unfold(1, n, 1)  # (N, W, n)
                match = (win[:, :, : n - 1] == seqs[:, -(n - 1):].unsqueeze(1)).all(-1)
                banned = torch.where(match, win[:, :, n - 1], torch.full_like(match, PAD, dtype=torch.long))
                logp.scatter_(1, banned, ninf)
            if t == max_len - 1:  # force termination
                eos_lp = logp[:, EOS].clone()
                logp.fill_(ninf)
                logp[:, EOS] = eos_lp
            V = logp.shape[1]
            cand = (scores.view(-1, 1) + logp).view(B, K * V)
            cand[done_t] = ninf
            top_s, top_i = cand.topk(2 * K, dim=1)
            src, tok = top_i // V, top_i % V
            is_eos = (tok == EOS) & torch.isfinite(top_s)
            rank_ok = torch.arange(2 * K, device=dev).unsqueeze(0) < K
            pairs = [(b, j) for b, j in (is_eos & rank_ok).nonzero().tolist() if not done[b]]
            if pairs:
                bj = torch.tensor(pairs, device=dev)
                g = bj[:, 0] * K + src[bj[:, 0], bj[:, 1]]
                toks = seqs.index_select(0, g)[:, 1:].tolist()
                sc = top_s[bj[:, 0], bj[:, 1]].tolist()
                for (b, _), tk, s in zip(pairs, toks, sc):
                    finished[b].append((tk, s / lp(t)))
            alive_s = top_s.masked_fill(is_eos, ninf)
            sel_s, sel = alive_s.topk(K, dim=1)
            new_src = (src.gather(1, sel) + torch.arange(B, device=dev).unsqueeze(1) * K).view(-1)
            new_tok = tok.gather(1, sel).view(-1, 1)
            seqs = torch.cat([seqs.index_select(0, new_src), new_tok], 1)
            self._reorder(cache, new_src)
            scores = sel_s
            # a batch item is done once it has K finished hypotheses that no live beam can beat
            check = [b for b in range(B) if not done[b] and len(finished[b]) >= K]
            if check:
                best_alive = (scores.max(1).values / lp(max_len - 1)).tolist()
                newly = []
                for b in check:
                    worst_kept = sorted(s for _, s in finished[b])[-K]
                    if worst_kept >= best_alive[b]:
                        done[b] = True
                        newly.append(b)
                if newly:
                    done_t[newly] = True
                if all(done):
                    break
        out = []
        for b in range(B):
            hyps = sorted(finished[b], key=lambda h: -h[1])
            if not hyps:
                hyps = [(seqs[b * K, 1:].tolist(), scores[b, 0].item())]
            out.append(hyps[:n_best])
        return out


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = CaptionModel(**ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck
