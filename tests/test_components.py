import numpy as np
import pytest

from scholarrag.chunking import get_chunker
from scholarrag.embeddings import HashingEmbedder, LSAEmbedder
from scholarrag.evaluation.metrics import (
    classification_report,
    mrr,
    ndcg_at_k,
    recall_at_k,
    retrieval_metrics,
)
from scholarrag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from scholarrag.schema import Chunk, Document, ScoredChunk
from scholarrag.vectorstores import get_vector_store

TEXT = ("# A Paper\n\n## Abstract\nDense retrieval maps text to vectors. It is fast. "
        "## Method\nWe propose a dual encoder. Negatives are mined with BM25. Training uses contrastive loss. "
        "## Limitations\nIt fails on rare entities. It needs labelled data.")


@pytest.mark.parametrize("name,kw", [("fixed", {"chunk_size": 10, "overlap": 2}),
                                     ("recursive", {"chunk_size": 80, "overlap": 10}),
                                     ("sentence", {"window": 2, "stride": 1}),
                                     ("section", {"chunk_size": 200, "overlap": 0, "min_words": 5})])
def test_chunkers_cover_text(name, kw):
    chunks = get_chunker(name, **kw).split(Document("d", TEXT, {"title": "A Paper"}))
    assert chunks and all(c.doc_id == "d" and c.text for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert "rare entities" in joined and "dual encoder" in joined
    assert len({c.id for c in chunks}) == len(chunks)


def test_semantic_chunker():
    text = ("Dense retrieval encodes passages as vectors. Dense retrieval vectors enable fast passage search. "
            "Passage vectors are searched with dense retrieval indexes. Pasta is boiled in salted water. "
            "Boiled pasta is served with tomato sauce. Tomato sauce and pasta make a simple dinner.")
    chunks = get_chunker("semantic", embedder=HashingEmbedder(512), min_sentences=2, buffer=0,
                         breakpoint_percentile=70).split(Document("d", text))
    assert len(chunks) == 2 and "Pasta" in chunks[1].text


def test_fixed_rejects_bad_overlap():
    with pytest.raises(ValueError):
        get_chunker("fixed", chunk_size=10, overlap=10)


def test_embedders_normalised():
    for emb in (HashingEmbedder(dim=64), LSAEmbedder(dim=4).fit(["a b c", "b c d", "x y z", "dense retrieval"])):
        v = emb.embed_documents(["dense retrieval vectors", "b c"])
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
        assert emb.embed_query("dense").shape == (v.shape[1],)


@pytest.mark.parametrize("store", ["numpy", "faiss-flat", "faiss-hnsw", "chroma", "qdrant"])
def test_vector_stores_agree(store):
    pytest.importorskip({"numpy": "numpy", "faiss-flat": "faiss", "faiss-hnsw": "faiss",
                         "chroma": "chromadb", "qdrant": "qdrant_client"}[store])
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(50, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [f"c{i}" for i in range(50)]
    s = get_vector_store(store)
    s.add(ids, vecs)
    hits = s.search(vecs[7], 3)
    assert hits[0][0] == "c7" and hits[0][1] == pytest.approx(1.0, abs=1e-3)


def _chunks():
    texts = ["BM25 is a lexical ranking function with term saturation",
             "Dense retrieval uses neural encoders and vector similarity",
             "Reciprocal rank fusion merges rankings from several systems",
             "Cooking pasta requires boiling salted water"]
    return [Chunk(f"c{i}", f"d{i}", t, {"title": f"Doc {i}"}) for i, t in enumerate(texts)]


def test_bm25_and_hybrid():
    chunks = _chunks()
    bm25 = BM25Retriever()
    bm25.index(chunks)
    assert bm25.retrieve("lexical ranking saturation", 1)[0].chunk.id == "c0"
    for fusion in ("rrf", "convex", "dbsf"):
        h = HybridRetriever(BM25Retriever(), DenseRetriever(HashingEmbedder(256)), fusion=fusion)
        h.index(chunks)
        top = h.retrieve("merge rankings fusion", 2)
        assert top[0].chunk.id == "c2"
        assert {"bm25", "dense", "fused"} <= set(top[0].details)


def test_rrf_math():
    chunks = _chunks()
    h = HybridRetriever(BM25Retriever(), DenseRetriever(HashingEmbedder(64)), fusion="rrf", rrf_k=60)
    h.chunks = {c.id: c for c in chunks}
    a = [ScoredChunk(chunks[0], 9.0), ScoredChunk(chunks[1], 1.0)]
    b = [ScoredChunk(chunks[1], 0.9), ScoredChunk(chunks[0], 0.1)]
    fused = h.fuse(a, b)
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[0].score == pytest.approx(fused[1].score)


def test_metrics():
    ranked, rel = ["a", "b", "c"], {"b", "z"}
    assert recall_at_k(ranked, rel, 3) == 0.5
    assert mrr(ranked, rel) == 0.5
    assert 0 < ndcg_at_k(ranked, rel) < 1
    m = retrieval_metrics(["d1", "d2", "d1"], ["x", "the answer", "y"], {"d2"}, "answer")
    assert m["passage_mrr@10"] == 0.5 and m["evidence@1"] == 0.0 and m["evidence@3"] == 1.0
    rep = classification_report(["a", "b", "b"], ["a", "b", "a"], ["a", "b"])
    assert rep["accuracy"] == pytest.approx(2 / 3)
