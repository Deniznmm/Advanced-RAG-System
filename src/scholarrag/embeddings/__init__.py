"""Embedding backends.

Spec strings accepted by :func:`get_embedder`:

* ``hashing`` / ``lsa`` -- offline baselines (no downloads)
* ``st:<hf-model-or-preset>`` -- e.g. ``st:qwen3-embedding-0.6b``, ``st:bge-m3``, ``st:BAAI/bge-base-en-v1.5``
* ``openai:<model>`` -- any OpenAI-compatible embeddings endpoint (OpenAI, Ollama, vLLM, TEI ...)
* a bare preset name, e.g. ``bge-m3``
"""

from __future__ import annotations

from typing import Any

from scholarrag.embeddings.base import Embedder, l2_normalize
from scholarrag.embeddings.neural import (
    EMBEDDING_PRESETS,
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
)
from scholarrag.embeddings.offline import HashingEmbedder, LSAEmbedder


def get_embedder(spec: str, **kwargs: Any) -> Embedder:
    s = spec.strip()
    low = s.lower()
    if low == "hashing":
        return HashingEmbedder(**kwargs)
    if low == "lsa":
        return LSAEmbedder(**kwargs)
    if low.startswith("st:"):
        return SentenceTransformerEmbedder(s[3:], **kwargs)
    if low.startswith("openai:"):
        return OpenAICompatibleEmbedder(model=s[7:], **kwargs)
    if low in EMBEDDING_PRESETS:
        return SentenceTransformerEmbedder(low, **kwargs)
    raise KeyError(f"Unknown embedder spec '{spec}'")


__all__ = [
    "EMBEDDING_PRESETS",
    "Embedder",
    "HashingEmbedder",
    "LSAEmbedder",
    "OpenAICompatibleEmbedder",
    "SentenceTransformerEmbedder",
    "get_embedder",
    "l2_normalize",
]
