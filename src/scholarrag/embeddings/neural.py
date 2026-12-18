"""Neural embedders: local Sentence-Transformers models and OpenAI-compatible embedding APIs."""

from __future__ import annotations

import os

import numpy as np

from scholarrag.embeddings.base import Embedder

# Curated presets of strong, current open embedding models. Each entry carries the
# query/document prefixes the model was trained with -- getting these wrong silently
# costs several points of nDCG, which is why they live in code, not in user configs.
EMBEDDING_PRESETS: dict[str, dict[str, str]] = {
    "qwen3-embedding-0.6b": {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "query_prefix": "Instruct: Given a scientific question, retrieve passages from research papers "
                        "that answer it\nQuery: ",
        "doc_prefix": "",
    },
    "bge-m3": {"model": "BAAI/bge-m3", "query_prefix": "", "doc_prefix": ""},
    "bge-small-en-v1.5": {
        "model": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
    },
    "e5-large-v2": {"model": "intfloat/e5-large-v2", "query_prefix": "query: ", "doc_prefix": "passage: "},
    "multilingual-e5-large-instruct": {
        "model": "intfloat/multilingual-e5-large-instruct",
        "query_prefix": "Instruct: Given a scientific question, retrieve relevant passages\nQuery: ",
        "doc_prefix": "",
    },
    "nomic-embed-text-v1.5": {
        "model": "nomic-ai/nomic-embed-text-v1.5",
        "query_prefix": "search_query: ",
        "doc_prefix": "search_document: ",
    },
    "gte-modernbert-base": {"model": "Alibaba-NLP/gte-modernbert-base", "query_prefix": "", "doc_prefix": ""},
    "all-minilm-l6-v2": {"model": "sentence-transformers/all-MiniLM-L6-v2", "query_prefix": "", "doc_prefix": ""},
}


class SentenceTransformerEmbedder(Embedder):
    """Any Sentence-Transformers compatible checkpoint from the Hugging Face Hub."""

    def __init__(self, model: str, query_prefix: str = "", doc_prefix: str = "",
                 batch_size: int = 32, device: str | None = None, trust_remote_code: bool = True):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("pip install 'scholarrag[neural]' to use neural embedders") from e
        preset = EMBEDDING_PRESETS.get(model)
        if preset:
            model, query_prefix, doc_prefix = preset["model"], preset["query_prefix"], preset["doc_prefix"]
        self.name = model.split("/")[-1]
        self.query_prefix, self.doc_prefix, self.batch_size = query_prefix, doc_prefix, batch_size
        self._model = SentenceTransformer(model, device=device, trust_remote_code=trust_remote_code)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def _embed(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.doc_prefix
        return self._model.encode([prefix + t for t in texts], batch_size=self.batch_size,
                                  normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False).astype(np.float32)


class OpenAICompatibleEmbedder(Embedder):
    """Embeddings over an OpenAI-compatible ``/v1/embeddings`` endpoint.

    Works with OpenAI (``text-embedding-3-large``), Ollama, vLLM, LM Studio,
    Hugging Face TEI, Together, etc. -- just point ``base_url`` at the server.
    """

    def __init__(self, model: str = "text-embedding-3-small", base_url: str | None = None,
                 api_key: str | None = None, dim: int | None = None, batch_size: int = 64, timeout: float = 60):
        import httpx

        self.name = model
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.batch_size, self._requested_dim = batch_size, dim
        self._client = httpx.Client(timeout=timeout)
        self.dim = dim or 0

    def _embed(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            payload: dict = {"model": self.name, "input": texts[i : i + self.batch_size]}
            if self._requested_dim:
                payload["dimensions"] = self._requested_dim
            r = self._client.post(f"{self.base_url}/embeddings", json=payload,
                                  headers={"Authorization": f"Bearer {self.api_key}"})
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            vectors.extend(d["embedding"] for d in data)
        arr = np.asarray(vectors, dtype=np.float32)
        self.dim = arr.shape[1]
        return arr
