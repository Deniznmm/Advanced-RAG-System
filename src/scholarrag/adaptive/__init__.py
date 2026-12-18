"""Adaptive retrieval: decide *whether* to retrieve, answer from parametric knowledge, or abstain.

Inspired by Self-RAG (Asai et al., 2023), Adaptive-RAG (Jeong et al., 2024) and work on
retrieval-necessity / self-knowledge estimation. The router combines three families of signals:

1. **Corpus affinity** -- does the query talk about things the index actually contains?
   (IDF-weighted vocabulary overlap, top BM25 strength, evidence coverage of the best chunk.)
2. **Query intent** -- light-weight linguistic cues: chit-chat, arithmetic, encyclopaedic
   definitions, real-time / personal information needs, explicit references to papers.
3. **Model self-knowledge** (optional) -- an LLM probe that self-reports whether it can answer
   without documents and whether the question is answerable at all.

A multinomial logistic-regression head is trained on labelled queries (``data/eval/router.jsonl``).
Without training data a transparent rule cascade is used instead.
"""

from __future__ import annotations

import json
import math
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from scholarrag.generation.prompts import ROUTER_PROBE_SYSTEM
from scholarrag.reranking import LexicalReranker
from scholarrag.schema import RetrievalDecision
from scholarrag.text import tokenize

if TYPE_CHECKING:  # pragma: no cover
    from scholarrag.generation.llm import LLM
    from scholarrag.retrieval import BM25Retriever

_PATTERNS: dict[str, re.Pattern[str]] = {
    "chit_chat": re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|evening)|how are you|who are you|"
                            r"what can you do|tell me a joke)\b", re.IGNORECASE),
    "arithmetic": re.compile(r"(\d+\s*[-+*/x^]\s*\d+)|\b(square root|sum of|multiply|divided by|percent of|"
                             r"convert \d+)\b", re.IGNORECASE),
    "definition": re.compile(r"^\s*(what is|what are|what does|define|explain|who (invented|wrote|is)|"
                             r"what's)\b", re.IGNORECASE),
    "realtime": re.compile(r"\b(today|tomorrow|yesterday|right now|currently|this week|latest news|stock price|"
                           r"weather|live score|next year|in 20[3-9]\d)\b", re.IGNORECASE),
    "personal": re.compile(r"\b(my|mine|our|phone number|home address|email address|password|salary of|"
                           r"private)\b", re.IGNORECASE),
    "paper_ref": re.compile(r"\b(paper|authors?|proposed|propose|according to|reported|report|table|ablation|"
                            r"benchmark|dataset|evaluated|evaluate|baseline|outperform|limitation|introduced)\b", re.IGNORECASE),
    "numeric_ask": re.compile(r"\b(how many|how much|what (score|accuracy|percentage|number)|which year)\b", re.IGNORECASE),
}

FEATURE_NAMES = ["corpus_affinity", "oov_ratio", "bm25_top", "bm25_gap", "coverage_top", "coverage_mean3",
                 "title_match", "log_terms", *[f"pat_{k}" for k in _PATTERNS], "llm_can_answer", "llm_answerable"]


@dataclass
class RouterOutput:
    decision: RetrievalDecision
    confidence: float
    signals: dict[str, float]
    probabilities: dict[str, float]


class AdaptiveRouter:
    def __init__(self, bm25: BM25Retriever, llm: LLM | None = None, use_llm_probe: bool = False,
                 probe_candidates: int = 10) -> None:
        self.bm25, self.llm = bm25, llm
        self.use_llm_probe = bool(use_llm_probe and llm is not None and not getattr(llm, "is_offline", False))
        self.probe_candidates = probe_candidates
        self._clf = None
        self._scaler = None
        self.classes_: list[str] = []

    # ------------------------------------------------------------------ features
    def features(self, query: str) -> dict[str, float]:
        idf = self.bm25.idf
        q_terms = list(dict.fromkeys(tokenize(query)))
        n = max(len(q_terms), 1)
        known = [t for t in q_terms if t in idf]
        max_idf = max(idf.values()) if idf else 1.0
        # IDF-weighted affinity: rare-but-present terms are strong evidence the corpus covers the query.
        weights = [max(idf.get(t, max_idf), 0.1) for t in q_terms] or [1.0]
        affinity = sum(w for t, w in zip(q_terms, weights) if t in idf) / sum(weights)
        scores = self.bm25.scores(query) if q_terms else np.zeros(1)
        top2 = np.sort(scores)[-2:] if scores.size > 1 else np.array([0.0, float(scores.max(initial=0))])
        ideal = sum(max(idf.get(t, 0.0), 0.0) for t in q_terms) * (self.bm25.k1 + 1) or 1.0
        bm25_top = float(min(top2[-1] / ideal, 1.0))
        bm25_gap = float(max(top2[-1] - top2[0], 0.0) / (top2[-1] + 1e-9))
        hits = self.bm25.retrieve(query, self.probe_candidates)
        if hits:
            f = LexicalReranker(idf=idf).features(query, hits)
            coverage_top, coverage_mean3, title_match = float(f[:, 0].max()), float(np.sort(f[:, 0])[-3:].mean()), \
                float(f[:, 3].max())
        else:
            coverage_top = coverage_mean3 = title_match = 0.0
        feats = {
            "corpus_affinity": affinity,
            "oov_ratio": 1.0 - len(known) / n,
            "bm25_top": bm25_top,
            "bm25_gap": bm25_gap,
            "coverage_top": coverage_top,
            "coverage_mean3": coverage_mean3,
            "title_match": title_match,
            "log_terms": math.log1p(len(q_terms)),
        }
        for k, p in _PATTERNS.items():
            feats[f"pat_{k}"] = 1.0 if p.search(query) else 0.0
        feats["llm_can_answer"], feats["llm_answerable"] = self._probe(query)
        return feats

    def _probe(self, query: str) -> tuple[float, float]:
        if not self.use_llm_probe:
            return 0.5, 0.5
        try:
            out = self.llm.complete_json([{"role": "system", "content": ROUTER_PROBE_SYSTEM},
                                          {"role": "user", "content": query}], max_tokens=150)
            conf = float(out.get("confidence", 0.5))
            can = conf if out.get("can_answer_without_documents") else 1 - conf
            return can, 1.0 if out.get("is_answerable_at_all", True) else 0.0
        except Exception:  # noqa: BLE001
            return 0.5, 0.5

    @staticmethod
    def _vector(feats: dict[str, float]) -> np.ndarray:
        return np.array([feats[k] for k in FEATURE_NAMES], dtype=np.float64)

    # ------------------------------------------------------------------ decision
    def rule_decide(self, f: dict[str, float]) -> tuple[RetrievalDecision, float]:
        evidence = 0.5 * f["coverage_top"] + 0.3 * f["corpus_affinity"] + 0.2 * f["bm25_top"]
        if f["pat_chit_chat"] or (f["pat_arithmetic"] and evidence < 0.5):
            return RetrievalDecision.PARAMETRIC, 0.9
        if evidence >= 0.62 or (f["pat_paper_ref"] and evidence >= 0.5):
            return RetrievalDecision.RETRIEVE, min(0.5 + evidence / 2, 0.99)
        if f["pat_realtime"] or f["pat_personal"]:
            return RetrievalDecision.ABSTAIN, 0.8
        if f["pat_definition"] and not f["pat_paper_ref"]:
            return RetrievalDecision.PARAMETRIC, 0.7
        if evidence < 0.35 or f["pat_paper_ref"] or f["pat_numeric_ask"]:
            return RetrievalDecision.ABSTAIN, 0.6
        return RetrievalDecision.RETRIEVE, 0.55

    def decide(self, query: str) -> RouterOutput:
        f = self.features(query)
        if self._clf is None:
            d, conf = self.rule_decide(f)
            probs = {d.value: conf}
        else:
            x = self._scaler.transform(self._vector(f)[None, :])
            p = self._clf.predict_proba(x)[0]
            probs = {c: float(v) for c, v in zip(self.classes_, p)}
            best = max(probs, key=probs.get)
            d, conf = RetrievalDecision(best), probs[best]
        return RouterOutput(d, conf, f, probs)

    # ------------------------------------------------------------------ learning
    def fit(self, queries: list[str], labels: list[str], C: float = 2.0) -> AdaptiveRouter:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        x = np.stack([self._vector(self.features(q)) for q in queries])
        self._scaler = StandardScaler().fit(x)
        self._clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(
            self._scaler.transform(x), labels)
        self.classes_ = list(self._clf.classes_)
        return self

    def feature_importance(self) -> dict[str, dict[str, float]]:
        if self._clf is None:
            return {}
        return {c: dict(zip(FEATURE_NAMES, map(float, row))) for c, row in zip(self.classes_, self._clf.coef_)}

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump({"clf": self._clf, "scaler": self._scaler, "classes": self.classes_}, fh)

    def load(self, path: str | Path) -> AdaptiveRouter:
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        self._clf, self._scaler, self.classes_ = state["clf"], state["scaler"], state["classes"]
        return self


def load_router_dataset(path: str | Path) -> tuple[list[str], list[str]]:
    qs, ys = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec: dict[str, Any] = json.loads(line)
            qs.append(rec["query"])
            ys.append(rec["label"])
    return qs, ys


__all__ = ["FEATURE_NAMES", "AdaptiveRouter", "RouterOutput", "load_router_dataset"]
