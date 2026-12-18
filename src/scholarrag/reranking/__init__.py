"""Second-stage rerankers.

First-stage retrievers are optimised for recall over millions of chunks; rerankers spend more
compute on a short candidate list (typically 20-100) to optimise precision at the top.

``none``            identity (keeps first-stage order)
``lexical``         offline feature-based cross-scorer (IDF coverage, bigrams, proximity, title match)
``ce:<model>``      cross-encoder, e.g. ``ce:bge-reranker-v2-m3``, ``ce:gte-reranker-modernbert-base``
``llm``             LLM-as-reranker (listwise relevance grading, RankGPT-style)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from scholarrag.generation.llm import LLM
from scholarrag.schema import ScoredChunk
from scholarrag.text import tokenize

RERANKER_PRESETS = {
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "bge-reranker-base": "BAAI/bge-reranker-base",
    "gte-reranker-modernbert-base": "Alibaba-NLP/gte-reranker-modernbert-base",
    "jina-reranker-v2": "jinaai/jina-reranker-v2-base-multilingual",
    "ms-marco-minilm-l6": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "ms-marco-minilm-l12": "cross-encoder/ms-marco-MiniLM-L-12-v2",
}


class Reranker(ABC):
    name = "reranker"

    @abstractmethod
    def score(self, query: str, candidates: list[ScoredChunk]) -> list[float]:
        ...

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int | None = None) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self.score(query, candidates)
        out = []
        for sc, s in sorted(zip(candidates, scores), key=lambda p: -p[1]):
            details = dict(sc.details)
            details["first_stage"] = sc.score
            details["rerank"] = float(s)
            out.append(ScoredChunk(sc.chunk, float(s), f"rerank-{self.name}", details))
        return out[:top_k] if top_k else out


class IdentityReranker(Reranker):
    name = "none"

    def score(self, query: str, candidates: list[ScoredChunk]) -> list[float]:
        return [c.score for c in candidates]


class LexicalReranker(Reranker):
    """A transparent, offline cross-scorer that looks at query *and* passage jointly.

    Unlike BM25 (bag of words, independent of other query terms) it rewards passages that
    cover the *whole* information need, keep query terms close together, match bigrams
    verbatim, and come from a paper whose title matches the query.
    """

    name = "lexical"

    def __init__(self, idf: dict[str, float] | None = None, weights: dict[str, float] | None = None) -> None:
        self.idf = idf or {}
        self.w = {"coverage": 0.40, "bigram": 0.15, "proximity": 0.15, "title": 0.10, "first_stage": 0.20}
        if weights:
            self.w.update(weights)

    def _idf(self, t: str) -> float:
        return max(self.idf.get(t, 1.5), 0.05)

    @staticmethod
    def _min_window(positions: dict[str, list[int]]) -> int:
        events = sorted((p, t) for t, ps in positions.items() for p in ps)
        need, have, best, left = len(positions), {}, math.inf, 0
        for pos, term in events:
            have[term] = have.get(term, 0) + 1
            while len(have) == need:
                best = min(best, pos - events[left][0] + 1)
                lt = events[left][1]
                have[lt] -= 1
                if have[lt] == 0:
                    del have[lt]
                left += 1
        return int(best) if best < math.inf else 10_000

    def features(self, query: str, candidates: list[ScoredChunk]) -> np.ndarray:
        q = list(dict.fromkeys(tokenize(query)))
        q_bigrams = {f"{a} {b}" for a, b in zip(q, q[1:])}
        total_idf = sum(self._idf(t) for t in q) or 1.0
        first = np.array([c.score for c in candidates], dtype=np.float64)
        first = (first - first.min()) / (first.max() - first.min()) if first.max() > first.min() else np.ones_like(first)
        rows = []
        for c, fs in zip(candidates, first):
            toks = tokenize(c.chunk.text)
            tset = set(toks)
            present = [t for t in q if t in tset]
            coverage = sum(self._idf(t) for t in present) / total_idf
            bigrams = {f"{a} {b}" for a, b in zip(toks, toks[1:])}
            bigram = len(q_bigrams & bigrams) / len(q_bigrams) if q_bigrams else 0.0
            if len(present) >= 2:
                pos: dict[str, list[int]] = {}
                for i, t in enumerate(toks):
                    if t in present:
                        pos.setdefault(t, []).append(i)
                proximity = len(present) / self._min_window(pos)
            else:
                proximity = 0.0
            title_toks = set(tokenize(c.chunk.title))
            title = sum(self._idf(t) for t in q if t in title_toks) / total_idf
            rows.append([coverage, bigram, min(proximity, 1.0), title, fs])
        return np.asarray(rows)

    def score(self, query: str, candidates: list[ScoredChunk]) -> list[float]:
        f = self.features(query, candidates)
        w = np.array([self.w["coverage"], self.w["bigram"], self.w["proximity"], self.w["title"],
                      self.w["first_stage"]])
        return (f @ w).tolist()


class CrossEncoderReranker(Reranker):
    def __init__(self, model: str = "bge-reranker-v2-m3", batch_size: int = 16, max_length: int = 512,
                 device: str | None = None) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install 'scholarrag[neural]' to use cross-encoder rerankers") from e
        hf_id = RERANKER_PRESETS.get(model, model)
        self.name = hf_id.split("/")[-1]
        self.batch_size = batch_size
        self._model = CrossEncoder(hf_id, max_length=max_length, device=device, trust_remote_code=True)

    def score(self, query: str, candidates: list[ScoredChunk]) -> list[float]:
        pairs = [(query, f"{c.chunk.title}. {c.chunk.text}") for c in candidates]
        return [float(s) for s in self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)]


class LLMReranker(Reranker):
    """Grades all candidates in one listwise call: {"scores": [0-10, ...]}."""

    name = "llm"

    def __init__(self, llm: LLM, max_chars_per_passage: int = 700) -> None:
        self.llm, self.max_chars = llm, max_chars_per_passage

    def score(self, query: str, candidates: list[ScoredChunk]) -> list[float]:
        passages = "\n\n".join(f"[{i}] {c.chunk.text[: self.max_chars]}" for i, c in enumerate(candidates))
        msgs = [
            {"role": "system", "content": "Rate how well each passage answers the query on a 0-10 scale. "
                                          'Return JSON {"scores": [..]} with one number per passage, in order.'},
            {"role": "user", "content": f"Query: {query}\n\nPassages:\n{passages}"},
        ]
        try:
            scores = self.llm.complete_json(msgs)["scores"]
            if len(scores) == len(candidates):
                return [float(s) for s in scores]
        except Exception:  # noqa: BLE001 - fall back to first-stage order on any model error
            pass
        return [c.score for c in candidates]


def mmr(query_vec: np.ndarray, cand_vecs: np.ndarray, k: int, lambda_: float = 0.7) -> list[int]:
    """Maximal Marginal Relevance: trade relevance against redundancy among selected chunks."""
    selected: list[int] = []
    rel = cand_vecs @ query_vec
    remaining = list(range(len(cand_vecs)))
    while remaining and len(selected) < k:
        if not selected:
            best = int(np.argmax(rel[remaining]))
        else:
            red = np.max(cand_vecs[remaining] @ cand_vecs[selected].T, axis=1)
            best = int(np.argmax(lambda_ * rel[remaining] - (1 - lambda_) * red))
        selected.append(remaining.pop(best))
    return selected


def get_reranker(spec: str | None, llm: LLM | None = None, idf: dict[str, float] | None = None,
                 **kwargs: Any) -> Reranker:
    if not spec or spec.lower() == "none":
        return IdentityReranker()
    low = spec.lower()
    if low == "lexical":
        return LexicalReranker(idf=idf, **kwargs)
    if low == "llm":
        if llm is None:
            raise ValueError("LLM reranker needs an llm")
        return LLMReranker(llm, **kwargs)
    if low.startswith("ce:"):
        return CrossEncoderReranker(spec[3:], **kwargs)
    if low in RERANKER_PRESETS:
        return CrossEncoderReranker(low, **kwargs)
    raise KeyError(f"Unknown reranker '{spec}'")


__all__ = [
    "RERANKER_PRESETS",
    "CrossEncoderReranker",
    "IdentityReranker",
    "LLMReranker",
    "LexicalReranker",
    "Reranker",
    "get_reranker",
    "mmr",
]
