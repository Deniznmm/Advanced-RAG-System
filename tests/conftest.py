from pathlib import Path

import pytest

from scholarrag import ScholarRAG, ScholarRAGConfig
from scholarrag.ingestion import load_jsonl

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def docs():
    return load_jsonl(ROOT / "data/corpus/papers.jsonl")


@pytest.fixture(scope="session")
def rag(docs):
    cfg = ScholarRAGConfig()
    cfg.retrieval.vector_store = "numpy"
    cfg.router.train_data = str(ROOT / "data/eval/router.jsonl")
    return ScholarRAG(cfg).index(docs)
