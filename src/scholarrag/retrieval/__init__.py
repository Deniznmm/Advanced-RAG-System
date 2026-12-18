"""Sparse (BM25), dense (vector) and hybrid retrieval with score fusion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Literal

import numpy as np

from scholarrag.embeddings.base import Embedder
from scholarrag.schema import Chunk, ScoredChunk
from scholarrag.text import tokenize
from scholarrag.vectorstores import NumpyStore, VectorStore


class Retriever(ABC):
    name = "retriever"

    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}

    @abstractmethod
    def index(self, chunks: list[Chunk]) -> None:
        ...

    @abstractmethod
    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]:
        ...


class BM25Retriever(Retriever):
    """Okapi BM25 over stemmed, stop-word-filtered tokens (``rank_bm25``)."""

    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75, include_title: bool = True) -> None:
        super().__init__()
        self.k1, self.b, self.include_title = k1, b, include_title
        self._ids: list[str] = []
        self._bm25 = None
        self.idf: dict[str, float] = {}

    def _doc_tokens(self, c: Chunk) -> list[str]:
        text = f"{c.title}. {c.text}" if self.include_title else c.text
        return tokenize(text)

    def index(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        self.chunks = {c.id: c for c in chunks}
        self._ids = [c.id for c in chunks]
        self._bm25 = BM25Okapi([self._doc_tokens(c) for c in chunks], k1=self.k1, b=self.b)
        self.idf = dict(self._bm25.idf)

    def scores(self, query: str) -> np.ndarray:
        if self._bm25 is None:
            raise RuntimeError("index() first")
        return np.asarray(self._bm25.get_scores(tokenize(query)), dtype=np.float32)

    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]:
        s = self.scores(query)
        k = min(k, len(self._ids))
        top = np.argsort(-s)[:k]
        return [ScoredChunk(self.chunks[self._ids[i]], float(s[i]), "bm25", {"bm25": float(s[i])})
                for i in top if s[i] > 0]


class DenseRetriever(Retriever):
    """Bi-encoder retrieval: embed chunks once, nearest-neighbour search at query time."""

    name = "dense"

    def __init__(self, embedder: Embedder, store: VectorStore | None = None, include_title: bool = True) -> None:
        super().__init__()
        self.embedder, self.store, self.include_title = embedder, store or NumpyStore(), include_title

    def _text(self, c: Chunk) -> str:
        return f"{c.title}. {c.text}" if self.include_title else c.text

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = {c.id: c for c in chunks}
        texts = [self._text(c) for c in chunks]
        self.embedder.fit(texts)
        self.store.add([c.id for c in chunks], self.embedder.embed_documents(texts))

    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]:
        hits = self.store.search(self.embedder.embed_query(query), k)
        return [ScoredChunk(self.chunks[i], s, "dense", {"dense": s}) for i, s in hits]


FusionMethod = Literal["rrf", "convex", "dbsf"]


def _minmax(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    return {k: (v - lo) / (hi - lo) if hi > lo else 1.0 for k, v in values.items()}


def _dbsf(values: dict[str, float]) -> dict[str, float]:
    """Distribution-Based Score Fusion: normalise with mean +- 3 std (used by Qdrant)."""
    if not values:
        return {}
    arr = np.array(list(values.values()))
    mu, sd = arr.mean(), arr.std() or 1.0
    lo, hi = mu - 3 * sd, mu + 3 * sd
    return {k: float(np.clip((v - lo) / (hi - lo), 0, 1)) for k, v in values.items()}


class HybridRetriever(Retriever):
    """Fuse lexical and semantic rankings.

    * ``rrf``    -- Reciprocal Rank Fusion, score = sum_i w_i / (k_rrf + rank_i). Scale-free, robust default.
    * ``convex`` -- alpha * norm(dense) + (1 - alpha) * norm(bm25) with min-max normalisation.
    * ``dbsf``   -- convex combination over distribution-based normalisation.
    """

    name = "hybrid"

    def __init__(self, sparse: BM25Retriever, dense: DenseRetriever, fusion: FusionMethod = "rrf",
                 alpha: float = 0.5, rrf_k: int = 60, candidate_k: int = 50) -> None:
        super().__init__()
        self.sparse, self.dense = sparse, dense
        self.fusion, self.alpha, self.rrf_k, self.candidate_k = fusion, alpha, rrf_k, candidate_k

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = {c.id: c for c in chunks}
        self.sparse.index(chunks)
        self.dense.index(chunks)

    def fuse(self, sparse_hits: list[ScoredChunk], dense_hits: list[ScoredChunk]) -> list[ScoredChunk]:
        s = {h.chunk.id: h.score for h in sparse_hits}
        d = {h.chunk.id: h.score for h in dense_hits}
        fused: dict[str, float] = defaultdict(float)
        if self.fusion == "rrf":
            for w, hits in ((1 - self.alpha, sparse_hits), (self.alpha, dense_hits)):
                for rank, h in enumerate(hits, start=1):
                    fused[h.chunk.id] += 2 * w / (self.rrf_k + rank)
        else:
            norm = _minmax if self.fusion == "convex" else _dbsf
            ns, nd = norm(s), norm(d)
            for cid in set(ns) | set(nd):
                fused[cid] = self.alpha * nd.get(cid, 0.0) + (1 - self.alpha) * ns.get(cid, 0.0)
        out = []
        for cid, score in sorted(fused.items(), key=lambda kv: -kv[1]):
            out.append(ScoredChunk(self.chunks[cid], score, f"hybrid-{self.fusion}",
                                   {"bm25": s.get(cid, 0.0), "dense": d.get(cid, 0.0), "fused": score}))
        return out

    def retrieve(self, query: str, k: int = 10) -> list[ScoredChunk]:
        n = max(k, self.candidate_k)
        return self.fuse(self.sparse.retrieve(query, n), self.dense.retrieve(query, n))[:k]


__all__ = ["BM25Retriever", "DenseRetriever", "HybridRetriever", "Retriever"]
