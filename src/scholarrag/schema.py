"""Core data structures shared by every component of ScholarRAG."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


@dataclass
class Document:
    """A source document (e.g. a paper) before chunking."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def title(self) -> str:
        return str(self.metadata.get("title", self.id))


@dataclass
class Chunk:
    """A retrievable unit of text produced by a chunker."""

    id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    start: int = 0
    end: int = 0

    @property
    def title(self) -> str:
        return str(self.metadata.get("title", self.doc_id))


@dataclass
class ScoredChunk:
    """A chunk with a relevance score and provenance of that score."""

    chunk: Chunk
    score: float
    source: str = "unknown"
    details: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "text": self.chunk.text,
            "score": round(float(self.score), 6),
            "source": self.source,
            "details": {k: round(float(v), 6) for k, v in self.details.items()},
        }


class RetrievalDecision(str, Enum):
    """What the adaptive router decided to do with a query."""

    RETRIEVE = "retrieve"  # ground the answer in the indexed corpus
    PARAMETRIC = "parametric"  # the model's own knowledge is sufficient
    ABSTAIN = "abstain"  # neither the corpus nor the model can answer reliably


@dataclass
class RAGAnswer:
    """Final output of the pipeline."""

    query: str
    answer: str
    decision: RetrievalDecision
    contexts: list[ScoredChunk] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    confidence: float = 0.0
    timings_ms: dict[str, float] = field(default_factory=dict)
    router_signals: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "decision": self.decision.value,
            "confidence": round(self.confidence, 4),
            "citations": self.citations,
            "contexts": [c.to_dict() for c in self.contexts],
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "router_signals": {k: round(float(v), 4) for k, v in self.router_signals.items()},
        }
