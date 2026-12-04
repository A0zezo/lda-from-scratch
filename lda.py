"""Latent Dirichlet Allocation via collapsed Gibbs sampling, in numpy."""
from __future__ import annotations
import numpy as np


class LDA:
    def __init__(self, n_topics: int, alpha: float = 0.1, beta: float = 0.01, seed: int = 0):
        if n_topics < 1 or alpha <= 0 or beta <= 0:
            raise ValueError("n_topics >= 1, alpha, beta > 0")
        self.k, self.alpha, self.beta = n_topics, alpha, beta
        self.rng = np.random.default_rng(seed)

    def fit(self, docs: list[list[int]], n_vocab: int, iters: int = 100) -> "LDA":
        k, V = self.k, n_vocab
        self.nkw = np.zeros((k, V), dtype=int)   # topic-word counts
        self.ndk = np.zeros((len(docs), k), dtype=int)  # doc-topic counts
        self.nk = np.zeros(k, dtype=int)
        self.z = []
        for d, doc in enumerate(docs):
            zd = self.rng.integers(0, k, len(doc))
            self.z.append(zd)
            for t, w in zip(zd, doc):
                self.nkw[t, w] += 1; self.ndk[d, t] += 1; self.nk[t] += 1
        for _ in range(iters):
            for d, doc in enumerate(docs):
                for i, w in enumerate(doc):
                    t = self.z[d][i]
                    self.nkw[t, w] -= 1; self.ndk[d, t] -= 1; self.nk[t] -= 1
                    p = (self.nkw[:, w] + self.beta) / (self.nk + V * self.beta) * (self.ndk[d] + self.alpha)
                    p = p / p.sum()
                    nt = self.rng.choice(k, p=p)
                    self.z[d][i] = nt
                    self.nkw[nt, w] += 1; self.ndk[d, nt] += 1; self.nk[nt] += 1
        return self

    @property
    def phi(self) -> np.ndarray:
        """topic-word distribution, topics x vocab"""
        return (self.nkw + self.beta) / (self.nk[:, None] + self.nkw.shape[1] * self.beta)

    @property
    def theta(self) -> np.ndarray:
        """doc-topic distribution, docs x topics"""
        return (self.ndk + self.alpha) / (self.ndk.sum(1, keepdims=True) + self.k * self.alpha)

    def top_words(self, vocab: list[str], n: int = 8) -> list[list[str]]:
        return [[vocab[i] for i in np.argsort(-self.phi[t])[:n]] for t in range(self.k)]

    def perplexity(self, docs: list[list[int]]) -> float:
        ll, N = 0.0, 0
        for d, doc in enumerate(docs):
            pw = self.theta[d] @ self.phi
            ll += float(np.log(np.maximum(pw[doc], 1e-12)).sum()); N += len(doc)
        return float(np.exp(-ll / max(N, 1)))
