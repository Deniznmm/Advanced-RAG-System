"""REST API. Run: ``scholarrag serve`` or ``uvicorn scholarrag.api.server:app``.

Environment:
    SCHOLARRAG_CONFIG   path to a YAML config (default: built-in defaults)
    SCHOLARRAG_CORPUS   JSONL file or directory of PDFs to index at startup
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from scholarrag import ScholarRAG, ScholarRAGConfig, __version__
from scholarrag.ingestion import load_directory, load_jsonl
from scholarrag.research import PaperAssistant
from scholarrag.schema import RetrievalDecision

STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg_path = os.getenv("SCHOLARRAG_CONFIG")
    cfg = ScholarRAGConfig.from_yaml(cfg_path) if cfg_path else ScholarRAGConfig()
    corpus = Path(os.getenv("SCHOLARRAG_CORPUS", "data/corpus/papers.jsonl"))
    docs = load_jsonl(corpus) if corpus.suffix == ".jsonl" else load_directory(corpus)
    STATE["rag"] = ScholarRAG(cfg).index(docs)
    STATE["assistant"] = PaperAssistant(STATE["rag"])
    yield
    STATE.clear()


app = FastAPI(title="ScholarRAG API", version=__version__, lifespan=lifespan,
              description="Hybrid search, reranking, adaptive retrieval and paper insight extraction.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(5, ge=1, le=50)
    force: RetrievalDecision | None = None


class SearchRequest(BaseModel):
    query: str
    k: int = Field(5, ge=1, le=50)


class CompareRequest(BaseModel):
    doc_ids: list[str] | None = None
    query: str | None = None
    k: int = 4


@app.get("/health")
def health() -> dict:
    rag: ScholarRAG = STATE["rag"]
    return {"status": "ok", "version": __version__, "documents": len(rag.documents), "chunks": len(rag.chunks),
            "llm": rag.llm.name, "retrieval": rag.config.retrieval.mode, "reranker": rag.config.reranker.model}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return STATE["rag"].answer(req.question, top_k=req.top_k, force=req.force).to_dict()


@app.post("/retrieve")
def retrieve(req: SearchRequest) -> dict:
    hits, timings = STATE["rag"].retrieve(req.query, req.k)
    return {"hits": [h.to_dict() for h in hits], "timings_ms": timings}


@app.post("/papers/search")
def search_papers(req: SearchRequest) -> list[dict]:
    return STATE["assistant"].search_papers(req.query, k=req.k)


@app.get("/papers/{doc_id}/insights")
def insights(doc_id: str) -> dict:
    if doc_id not in STATE["rag"].documents:
        raise HTTPException(404, f"Unknown paper '{doc_id}'")
    return STATE["assistant"].extract(doc_id).model_dump()


@app.post("/papers/compare")
def compare(req: CompareRequest) -> dict:
    if not req.doc_ids and not req.query:
        raise HTTPException(422, "Provide doc_ids or query")
    return STATE["assistant"].compare(req.doc_ids, query=req.query, k=req.k)
