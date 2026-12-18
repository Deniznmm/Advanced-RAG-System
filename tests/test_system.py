import pytest

from scholarrag.reranking import LexicalReranker
from scholarrag.research import PaperAssistant, RuleBasedExtractor
from scholarrag.schema import RetrievalDecision


def test_retrieval_finds_right_paper(rag):
    hits, timings = rag.retrieve("What scoring operator does late interaction use?", 5)
    assert hits[0].chunk.doc_id in {"khattab2020colbert", "santhanam2022colbertv2"}
    assert "retrieve" in timings


@pytest.mark.parametrize("query,expected", [
    ("What are the reflection tokens used by Self-RAG?", RetrievalDecision.RETRIEVE),
    ("Hello!", RetrievalDecision.PARAMETRIC),
    ("What is 17 * 23?", RetrievalDecision.PARAMETRIC),
    ("What is my bank account balance?", RetrievalDecision.ABSTAIN),
])
def test_router_decisions(rag, query, expected):
    assert rag.answer(query).decision is expected


def test_answer_has_citations(rag):
    ans = rag.answer("What is the lost in the middle effect?")
    assert ans.decision is RetrievalDecision.RETRIEVE
    assert ans.citations and all("::c" in c for c in ans.citations)
    assert "u-shaped" in ans.answer.lower()
    assert set(ans.to_dict()) >= {"answer", "decision", "contexts", "timings_ms"}


def test_lexical_reranker_scores(rag):
    hits, _ = rag.retrieve("How does ColBERTv2 shrink the size of its index?", 10)
    out = LexicalReranker(idf=rag.bm25.idf).rerank("How does ColBERTv2 shrink its index?", hits, 3)
    assert len(out) == 3 and out[0].score >= out[-1].score and "rerank" in out[0].details


def test_extraction(docs):
    doc = next(d for d in docs if d.id == "asai2024selfrag")
    ins = RuleBasedExtractor().extract(doc)
    assert {"PopQA", "TriviaQA"} <= set(ins.datasets)
    assert "citation precision" in [m.lower() for m in ins.metrics]
    assert ins.limitations and ins.methods


def test_paper_search_and_compare(rag):
    pa = PaperAssistant(rag)
    top = pa.search_papers("evaluation of retrieval augmented generation faithfulness", k=3)
    assert {"es2024ragas", "saadfalcon2024ares"} & {p["doc_id"] for p in top}
    out = pa.compare(["karpukhin2020dpr", "khattab2020colbert"])
    assert "| Paper |" in out["table_markdown"] and out["summary"]


def test_save_load(rag, tmp_path):
    from scholarrag import ScholarRAG

    rag.save(tmp_path)
    again = ScholarRAG.load(tmp_path)
    assert len(again.chunks) == len(rag.chunks)
    assert again.router is not None and again.router._clf is not None


def test_api(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from scholarrag.api.server import app

    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/ask", json={"question": "How does HyDE work?"}).json()
        assert r["decision"] in {"retrieve", "parametric", "abstain"}
        assert client.get("/papers/gao2023hyde/insights").status_code == 200
        assert client.get("/papers/nope/insights").status_code == 404
