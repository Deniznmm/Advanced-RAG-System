"""The end-to-end ScholarRAG pipeline: route -> retrieve -> rerank -> generate (with citations)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from scholarrag.adaptive import AdaptiveRouter, load_router_dataset
from scholarrag.chunking import get_chunker
from scholarrag.config import ScholarRAGConfig
from scholarrag.embeddings import get_embedder
from scholarrag.generation.llm import LLM, get_llm
from scholarrag.generation.prompts import ABSTAIN_MESSAGE, answer_messages, parametric_messages
from scholarrag.reranking import Reranker, get_reranker
from scholarrag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Retriever
from scholarrag.schema import Chunk, Document, RAGAnswer, RetrievalDecision, ScoredChunk
from scholarrag.vectorstores import get_vector_store

_NO_ANSWER = "do not contain enough information"


class ScholarRAG:
    def __init__(self, config: ScholarRAGConfig | None = None, llm: LLM | None = None) -> None:
        self.config = config or ScholarRAGConfig()
        c = self.config
        self.llm = llm or get_llm(c.llm.provider, c.llm.model,
                                  **({"base_url": c.llm.base_url} if c.llm.base_url else {}))
        self.embedder = None
        if c.retrieval.mode != "bm25" or c.chunking.strategy == "semantic":
            self.embedder = get_embedder(c.retrieval.embedder, **c.retrieval.embedder_params)
        self.chunker = get_chunker(c.chunking.strategy, embedder=self.embedder, **c.chunking.params)
        self.bm25 = BM25Retriever()
        self.retriever: Retriever = self._build_retriever()
        self.reranker: Reranker | None = None
        self.router: AdaptiveRouter | None = None
        self.documents: dict[str, Document] = {}
        self.chunks: list[Chunk] = []

    def _build_retriever(self) -> Retriever:
        r = self.config.retrieval
        if r.mode == "bm25":
            return self.bm25
        store = get_vector_store(r.vector_store, **r.vector_store_params)
        dense = DenseRetriever(self.embedder, store)
        if r.mode == "dense":
            return dense
        return HybridRetriever(self.bm25, dense, fusion=r.fusion, alpha=r.alpha, rrf_k=r.rrf_k,
                               candidate_k=r.candidate_k)

    # ------------------------------------------------------------------ indexing
    def index(self, documents: list[Document]) -> ScholarRAG:
        if self.chunks:
            raise RuntimeError("Index already built; create a new ScholarRAG to re-index")
        if self.config.chunking.strategy == "semantic" and self.embedder is not None:
            self.embedder.fit([d.text for d in documents])
        self.documents = {d.id: d for d in documents}
        self.chunks = self.chunker.split_many(documents)
        self.retriever.index(self.chunks)
        if not self.bm25.chunks:  # dense-only mode still needs BM25 for router features
            self.bm25.index(self.chunks)
        self.reranker = get_reranker(self.config.reranker.model, llm=self.llm, idf=self.bm25.idf)
        self._init_router()
        return self

    def _init_router(self) -> None:
        rc = self.config.router
        if not rc.enabled:
            return
        self.router = AdaptiveRouter(self.bm25, llm=self.llm, use_llm_probe=rc.use_llm_probe)
        if rc.model_path and Path(rc.model_path).exists():
            self.router.load(rc.model_path)
        elif rc.train_data and Path(rc.train_data).exists():
            qs, ys = load_router_dataset(rc.train_data)
            self.router.fit(qs, ys)

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, query: str, top_k: int | None = None) -> tuple[list[ScoredChunk], dict[str, float]]:
        top_k = top_k or self.config.retrieval.top_k
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        cands = self.retriever.retrieve(query, max(self.config.reranker.candidate_k, top_k))
        timings["retrieve"] = (time.perf_counter() - t0) * 1000
        if self.reranker is not None:
            t1 = time.perf_counter()
            cands = self.reranker.rerank(query, cands, top_k)
            timings["rerank"] = (time.perf_counter() - t1) * 1000
        return cands[:top_k], timings

    # ------------------------------------------------------------------ answering
    def answer(self, query: str, *, top_k: int | None = None, force: RetrievalDecision | None = None) -> RAGAnswer:
        timings: dict[str, float] = {}
        signals: dict[str, float] = {}
        decision, confidence = RetrievalDecision.RETRIEVE, 1.0
        if force is not None:
            decision = force
        elif self.router is not None:
            t0 = time.perf_counter()
            routed = self.router.decide(query)
            timings["route"] = (time.perf_counter() - t0) * 1000
            decision, confidence, signals = routed.decision, routed.confidence, routed.signals

        if decision is RetrievalDecision.ABSTAIN:
            return RAGAnswer(query, ABSTAIN_MESSAGE, decision, confidence=confidence, timings_ms=timings,
                             router_signals=signals)
        if decision is RetrievalDecision.PARAMETRIC:
            t0 = time.perf_counter()
            text = self.llm.chat(parametric_messages(query), temperature=self.config.llm.temperature,
                                 max_tokens=self.config.llm.max_tokens)
            timings["generate"] = (time.perf_counter() - t0) * 1000
            return RAGAnswer(query, text, decision, confidence=confidence, timings_ms=timings,
                             router_signals=signals)

        contexts, t = self.retrieve(query, top_k)
        timings.update(t)
        t0 = time.perf_counter()
        text = self.llm.chat(answer_messages(query, contexts), temperature=self.config.llm.temperature,
                             max_tokens=self.config.llm.max_tokens)
        timings["generate"] = (time.perf_counter() - t0) * 1000
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(contexts)})
        citations = [contexts[n - 1].chunk.id for n in cited]
        if _NO_ANSWER in text.lower():  # generator itself found the evidence insufficient
            decision = RetrievalDecision.ABSTAIN
        return RAGAnswer(query, text, decision, contexts, citations, confidence, timings, signals)

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.config.to_yaml(d / "config.yaml")
        with open(d / "documents.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps({"id": doc.id, "text": doc.text, "metadata": doc.metadata}) + "\n" for doc in self.documents.values())
        if self.router is not None and self.router._clf is not None:
            self.router.save(d / "router.pkl")

    @classmethod
    def load(cls, directory: str | Path, llm: LLM | None = None) -> ScholarRAG:
        from scholarrag.ingestion import load_jsonl

        d = Path(directory)
        cfg = ScholarRAGConfig.from_yaml(d / "config.yaml")
        if (d / "router.pkl").exists():
            cfg.router.model_path = str(d / "router.pkl")
        return cls(cfg, llm=llm).index(load_jsonl(d / "documents.jsonl"))
