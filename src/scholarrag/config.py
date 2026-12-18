"""Typed, YAML-backed configuration (pydantic v2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ChunkingConfig(BaseModel):
    strategy: Literal["fixed", "recursive", "sentence", "semantic", "section"] = "section"
    params: dict[str, Any] = Field(default_factory=lambda: {"chunk_size": 900, "overlap": 120})


class RetrievalConfig(BaseModel):
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    embedder: str = "lsa"  # e.g. "st:qwen3-embedding-0.6b", "openai:text-embedding-3-large"
    embedder_params: dict[str, Any] = Field(default_factory=dict)
    vector_store: str = "faiss"
    vector_store_params: dict[str, Any] = Field(default_factory=dict)
    fusion: Literal["rrf", "convex", "dbsf"] = "rrf"
    alpha: float = 0.5
    rrf_k: int = 60
    candidate_k: int = 50
    top_k: int = 5


class RerankerConfig(BaseModel):
    model: str = "none"  # none | lexical | llm | ce:bge-reranker-v2-m3 ...
    candidate_k: int = 30


class RouterConfig(BaseModel):
    enabled: bool = True
    train_data: str | None = "data/eval/router.jsonl"
    model_path: str | None = None
    use_llm_probe: bool = False


class LLMConfig(BaseModel):
    provider: str = "offline"  # offline | openai | ollama | anthropic | vllm | openrouter ...
    model: str | None = None
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int = 800


class ScholarRAGConfig(BaseModel):
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ScholarRAGConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(), sort_keys=False), encoding="utf-8")
