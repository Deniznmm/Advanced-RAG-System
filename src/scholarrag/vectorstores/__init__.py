"""Vector store backends behind one tiny interface.

``numpy``   exact brute-force (reference implementation, zero dependencies)
``faiss``   FAISS flat inner product (exact) -- ``faiss-hnsw`` for approximate HNSW
``chroma``  ChromaDB (in-memory by default, persistent with ``path=``)
``qdrant``  Qdrant (in-process ``:memory:`` by default, or a server via ``url=``)
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class VectorStore(ABC):
    name = "base"

    @abstractmethod
    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        ...

    @abstractmethod
    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        ...

    def search_batch(self, queries: np.ndarray, k: int) -> list[list[tuple[str, float]]]:
        return [self.search(q, k) for q in queries]

    def __len__(self) -> int:  # pragma: no cover - overridden
        return 0


class NumpyStore(VectorStore):
    name = "numpy"

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._mat = np.zeros((0, 0), dtype=np.float32)

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        self._mat = vectors if self._mat.size == 0 else np.vstack([self._mat, vectors])
        self._ids.extend(ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        scores = self._mat @ np.asarray(query, dtype=np.float32)
        k = min(k, len(self._ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top]

    def __len__(self) -> int:
        return len(self._ids)


class FaissStore(VectorStore):
    def __init__(self, index_type: str = "flat", hnsw_m: int = 32, ef_search: int = 128) -> None:
        import faiss  # noqa: F401

        self.index_type, self.hnsw_m, self.ef_search = index_type, hnsw_m, ef_search
        self.name = "faiss-hnsw" if index_type == "hnsw" else "faiss-flat"
        self._index = None
        self._ids: list[str] = []

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        import faiss

        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self._index is None:
            d = vectors.shape[1]
            if self.index_type == "hnsw":
                self._index = faiss.IndexHNSWFlat(d, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
                self._index.hnsw.efSearch = self.ef_search
            else:
                self._index = faiss.IndexFlatIP(d)
        self._index.add(vectors)
        self._ids.extend(ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        return self.search_batch(np.asarray(query)[None, :], k)[0]

    def search_batch(self, queries: np.ndarray, k: int) -> list[list[tuple[str, float]]]:
        if self._index is None:
            return [[] for _ in queries]
        scores, idx = self._index.search(np.ascontiguousarray(queries, dtype=np.float32), min(k, len(self._ids)))
        return [[(self._ids[i], float(s)) for i, s in zip(row_i, row_s) if i >= 0]
                for row_i, row_s in zip(idx, scores)]

    def __len__(self) -> int:
        return len(self._ids)


class ChromaStore(VectorStore):
    name = "chroma"

    def __init__(self, path: str | None = None, collection: str | None = None) -> None:
        import chromadb
        from chromadb.config import Settings

        settings = Settings(anonymized_telemetry=False, allow_reset=True)
        self._client = (chromadb.PersistentClient(path=path, settings=settings) if path
                        else chromadb.EphemeralClient(settings=settings))
        self._col = self._client.get_or_create_collection(
            collection or f"scholarrag_{uuid.uuid4().hex[:8]}", metadata={"hnsw:space": "cosine"},
            embedding_function=None)

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        for i in range(0, len(ids), 4000):  # Chroma has a max batch size
            self._col.add(ids=ids[i : i + 4000], embeddings=np.asarray(vectors[i : i + 4000]).tolist())

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        res = self._col.query(query_embeddings=[np.asarray(query).tolist()], n_results=min(k, len(self)))
        return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]

    def __len__(self) -> int:
        return self._col.count()


class QdrantStore(VectorStore):
    name = "qdrant"

    def __init__(self, url: str | None = None, location: str = ":memory:", collection: str | None = None) -> None:
        from qdrant_client import QdrantClient

        self._client = QdrantClient(url=url) if url else QdrantClient(location=location)
        self._collection = collection or f"scholarrag_{uuid.uuid4().hex[:8]}"
        self._ids: list[str] = []
        self._created = False

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        from qdrant_client.models import Distance, PointStruct, VectorParams

        if not self._created:
            self._client.create_collection(
                self._collection, vectors_config=VectorParams(size=int(vectors.shape[1]), distance=Distance.COSINE))
            self._created = True
        offset = len(self._ids)
        points = [PointStruct(id=offset + j, vector=np.asarray(v).tolist(), payload={"cid": cid})
                  for j, (cid, v) in enumerate(zip(ids, vectors))]
        for i in range(0, len(points), 512):
            self._client.upsert(self._collection, points=points[i : i + 512])
        self._ids.extend(ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        res = self._client.query_points(self._collection, query=np.asarray(query).tolist(), limit=k)
        return [(self._ids[int(p.id)], float(p.score)) for p in res.points]

    def __len__(self) -> int:
        return len(self._ids)


def get_vector_store(name: str, **kwargs: Any) -> VectorStore:
    n = name.lower()
    if n == "numpy":
        return NumpyStore()
    if n in ("faiss", "faiss-flat"):
        return FaissStore("flat", **kwargs)
    if n == "faiss-hnsw":
        return FaissStore("hnsw", **kwargs)
    if n == "chroma":
        return ChromaStore(**kwargs)
    if n == "qdrant":
        return QdrantStore(**kwargs)
    raise KeyError(f"Unknown vector store '{name}'")


__all__ = ["ChromaStore", "FaissStore", "NumpyStore", "QdrantStore", "VectorStore", "get_vector_store"]
