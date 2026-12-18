"""ScholarRAG interactive demo.  Run:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from scholarrag import ScholarRAG, ScholarRAGConfig
from scholarrag.ingestion import load_jsonl
from scholarrag.research import PaperAssistant

st.set_page_config(page_title="ScholarRAG", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Indexing papers…")
def load(mode: str, fusion: str, reranker: str, embedder: str, provider: str, model: str) -> ScholarRAG:
    cfg = ScholarRAGConfig()
    cfg.retrieval.mode, cfg.retrieval.fusion, cfg.retrieval.embedder = mode, fusion, embedder
    cfg.reranker.model = reranker
    cfg.llm.provider, cfg.llm.model = provider, (model or None)
    return ScholarRAG(cfg).index(load_jsonl("data/corpus/papers.jsonl"))


with st.sidebar:
    st.title("📚 ScholarRAG")
    st.caption("Advanced RAG for scientific literature")
    mode = st.selectbox("Retrieval", ["hybrid", "bm25", "dense"])
    fusion = st.selectbox("Fusion", ["rrf", "convex", "dbsf"], disabled=mode != "hybrid")
    embedder = st.text_input("Embedder", "lsa", help="lsa | hashing | st:bge-m3 | st:qwen3-embedding-0.6b | openai:…")
    reranker = st.text_input("Reranker", "none", help="none | lexical | llm | ce:bge-reranker-v2-m3")
    provider = st.selectbox("LLM provider", ["offline", "ollama", "openai", "anthropic"])
    model = st.text_input("LLM model", "", help="e.g. qwen3:8b for Ollama, gpt-4.1-mini, claude-sonnet-5-5")

rag = load(mode, fusion, reranker, embedder, provider, model)
assistant = PaperAssistant(rag)
tab_ask, tab_search, tab_compare, tab_bench = st.tabs(["💬 Ask", "🔎 Search papers", "⚖️ Compare", "📊 Benchmark"])

with tab_ask:
    q = st.text_input("Ask a question about the papers", "Where should the most relevant passage go in a long prompt?")
    if q:
        ans = rag.answer(q)
        badge = {"retrieve": "🟢 RETRIEVE", "parametric": "🔵 PARAMETRIC", "abstain": "🟡 ABSTAIN"}[ans.decision.value]
        st.markdown(f"**Router decision:** {badge} · confidence `{ans.confidence:.2f}`")
        st.info(ans.answer)
        for i, c in enumerate(ans.contexts, 1):
            with st.expander(f"[{i}] {c.chunk.title} — score {c.score:.3f}"):
                st.write(c.chunk.text)
                st.json(c.details)
        with st.expander("Router signals"):
            st.json(ans.router_signals)

with tab_search:
    sq = st.text_input("Search", "adaptive retrieval decides when to retrieve")
    if sq:
        st.dataframe(pd.DataFrame(assistant.search_papers(sq, k=8)), use_container_width=True)

with tab_compare:
    options = {d.title: d.id for d in rag.documents.values()}
    picked = st.multiselect("Papers", list(options), default=list(options)[10:13])
    if picked:
        out = assistant.compare([options[p] for p in picked])
        st.markdown(out["table_markdown"])
        st.success(out["summary"])

with tab_bench:
    res = Path("benchmarks/results/results.json")
    if res.exists():
        data = json.loads(res.read_text())
        for exp, rows in data["results"].items():
            st.subheader(exp.replace("_", " ").title())
            st.dataframe(pd.DataFrame([r for r in rows if r.get("status") == "ok"]).drop(
                columns=["confusion_matrix", "labels"], errors="ignore"), use_container_width=True)
        for png in sorted(Path("benchmarks/results/figures").glob("*.png")):
            st.image(str(png))
    else:
        st.warning("Run `scholarrag benchmark` first.")
