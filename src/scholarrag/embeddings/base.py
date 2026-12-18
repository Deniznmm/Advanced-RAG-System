from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class Embedder(ABC):
    """Maps text to L2-normalised dense vectors (so dot product == cosine similarity)."""

    name: str = "embedder"
    dim: int = 0

    def fit(self, texts: list[str]) -> Embedder:
        """Corpus-fitted embedders (e.g. LSA) override this; neural models are no-ops."""
        return self

    @abstractmethod
    def _embed(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        ...

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(self._embed(texts, is_query=False))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._embed([text], is_query=True))[0]
