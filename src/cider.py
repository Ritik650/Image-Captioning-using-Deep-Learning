"""Fast CIDEr-D (Vedantam et al., 2015) with document frequencies fixed from TRAINING captions.

Used as the reward for self-critical sequence training. Matches pycocoevalcap's CIDEr-D
(n=1..4, sigma=6, clipped tf-idf, x10) except that the idf statistics come from the training
corpus rather than from the evaluated set, which is what SCST requires.
"""
import math
from collections import Counter, defaultdict


def _ngrams(words, n_max=4):
    out = []
    for n in range(1, n_max + 1):
        out.append(Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1)))
    return out


class CiderD:
    def __init__(self, corpus, n=4, sigma=6.0):
        self.n, self.sigma = n, sigma
        self.df = defaultdict(float)
        for cap in corpus:
            for counts in _ngrams(cap.split(), n):
                for g in counts:
                    self.df[g] += 1
        self.log_n = math.log(float(len(corpus)))

    def _vec(self, counts_list):
        vec, norm = [], []
        for counts in counts_list:
            v = {g: tf * (self.log_n - math.log(max(1.0, self.df.get(g, 0.0)))) for g, tf in counts.items()}
            vec.append(v)
            norm.append(math.sqrt(sum(x * x for x in v.values())))
        return vec, norm

    def prepare_ref(self, ref):
        words = ref.split()
        vec, norm = self._vec(_ngrams(words, self.n))
        return vec, norm, len(words)

    def score(self, hyp, ref_prepared):
        rvec, rnorm, rlen = ref_prepared
        words = hyp.split()
        hvec, hnorm = self._vec(_ngrams(words, self.n))
        delta = len(words) - rlen
        total = 0.0
        for k in range(self.n):
            val = sum(min(x, rvec[k][g]) * rvec[k][g] for g, x in hvec[k].items() if g in rvec[k])
            if hnorm[k] != 0 and rnorm[k] != 0:
                val /= hnorm[k] * rnorm[k]
            total += val * math.exp(-(delta ** 2) / (2 * self.sigma ** 2))
        return total / self.n * 10.0
