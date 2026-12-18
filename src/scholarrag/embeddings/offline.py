"""Embedders that need no model download (CI, air-gapped machines, fast baselines)."""

from __future__ import annotations

import hashlib

import numpy as np

from scholarrag.embeddings.base import Embedder
from scholarrag.text import tokenize


class HashingEmbedder(Embedder):
    """Signed feature hashing of unigrams + bigrams with sub-linear TF.

    A fully stateless lexical "dense" baseline: no fitting, no downloads.
    """

    name = "hashing"

    def __init__(self, dim: int = 1024, ngram: int = 2):
        self.dim, self.ngram = dim, ngram

    def _bucket(self, feat: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def _embed(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            feats = list(toks)
            for n in range(2, self.ngram + 1):
                feats += [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]
            counts: dict[str, int] = {}
            for f in feats:
                counts[f] = counts.get(f, 0) + 1
            for f, c in counts.items():
                idx, sign = self._bucket(f)
                out[row, idx] += sign * (1.0 + np.log(c))
        return out


class LSAEmbedder(Embedder):
    """TF-IDF -> truncated SVD (Latent Semantic Analysis).

    Captures co-occurrence semantics (synonymy) that pure lexical matching misses,
    which makes it a meaningful *semantic* stand-in when neural models are unavailable.
    """

    name = "lsa"

    def __init__(self, dim: int = 256, min_df: int = 1, sublinear_tf: bool = True):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.dim = dim
        self._vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                    ngram_range=(1, 2), min_df=min_df, sublinear_tf=sublinear_tf)
        self._svd = TruncatedSVD(n_components=dim, random_state=13)
        self._fitted = False

    def fit(self, texts: list[str]) -> LSAEmbedder:
        x = self._vec.fit_transform(texts)
        n_comp = max(2, min(self.dim, x.shape[0] - 1, x.shape[1] - 1))
        if n_comp != self._svd.n_components:
            from sklearn.decomposition import TruncatedSVD

            self._svd = TruncatedSVD(n_components=n_comp, random_state=13)
        self._svd.fit(x)
        self.dim = n_comp
        self._fitted = True
        return self

    def _embed(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LSAEmbedder must be fit() on the corpus before use")
        return self._svd.transform(self._vec.transform(texts)).astype(np.float32)
