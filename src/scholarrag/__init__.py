"""ScholarRAG -- an advanced, benchmark-driven RAG system for scientific literature."""

from scholarrag.config import ScholarRAGConfig
from scholarrag.pipeline import ScholarRAG
from scholarrag.schema import Chunk, Document, RAGAnswer, RetrievalDecision, ScoredChunk

__version__ = "1.0.0"
__all__ = ["Chunk", "Document", "RAGAnswer", "RetrievalDecision", "ScholarRAG", "ScholarRAGConfig",
           "ScoredChunk", "__version__"]
