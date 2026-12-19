<p align="center">
  <img src="docs/assets/banner.svg" alt="ScholarRAG — Advanced Retrieval-Augmented Generation for Scientific Literature" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Deniznmm/advanced-rag-system/actions/workflows/ci.yml"><img src="https://github.com/Deniznmm/advanced-rag-system/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/retrieval-BM25%20%E2%8A%95%20Dense%20(RRF)-257de0" alt="Hybrid retrieval">
  <img src="https://img.shields.io/badge/reranking-cross--encoder%20%7C%20LLM-00b894" alt="Reranking">
  <img src="https://img.shields.io/badge/adaptive%20RAG-retrieve%20%7C%20parametric%20%7C%20abstain-f2a600" alt="Adaptive RAG">
  <img src="https://img.shields.io/badge/vector%20DBs-FAISS%20%7C%20Qdrant%20%7C%20Chroma-6a4ce2" alt="Vector DBs">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT">
</p>

<p align="center">
  <b>A research-grade RAG system that searches scientific papers, compares methods, extracts datasets / algorithms / metrics / limitations,<br>
  and knows <i>when</i> to retrieve, when its own knowledge is enough, and when to say <i>"I don't know"</i>.</b>
</p>

<p align="center">
  <a href="#-highlights">Highlights</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-benchmark-results">Results</a> •
  <a href="#-quick-start">Quick start</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-configuration">Configuration</a> •
  <a href="#-project-structure">Structure</a>
</p>

---

## 🎬 Video overview

<p align="center">
  <a href="docs/assets/scholarrag-overview.mp4">
    <img src="docs/assets/scholarrag-preview.gif" alt="ScholarRAG video overview (click for the full 90-second video)" width="88%">
  </a>
  <br>
  <sub>▶️ <a href="docs/assets/scholarrag-overview.mp4"><b>Watch the full 90-second overview (MP4)</b></a> — the problem, architecture, adaptive routing, hybrid search, reranking, paper insights and benchmark results. Rendered from code: <a href="docs/video/make_video.py"><code>docs/video/make_video.py</code></a>.</sub>
</p>

---

## ✨ Highlights

ScholarRAG is one cohesive system that implements five advanced RAG capabilities, each as a swappable, tested and benchmarked component:

| # | Capability | What it does | Where |
|:-:|---|---|---|
| 🔬 | **Research assistant for papers** | Paper-level search, structured extraction of **task · methods · datasets · metrics · results · limitations**, and side-by-side **method comparison** tables with a synthesis paragraph | [`research/`](src/scholarrag/research/__init__.py) |
| 🔀 | **Hybrid search** | **BM25 ⊕ dense vectors** with three fusion strategies — **Reciprocal Rank Fusion**, convex combination (α-sweep) and **Distribution-Based Score Fusion** — plus a lexical-vs-paraphrase quality comparison | [`retrieval/`](src/scholarrag/retrieval/__init__.py) |
| 🎯 | **Reranking** | Second-stage rerankers: **cross-encoders** (`bge-reranker-v2-m3`, `gte-reranker-modernbert-base`, MS MARCO MiniLM), **LLM listwise reranking** (RankGPT-style), a transparent offline feature reranker, and **MMR** diversification | [`reranking/`](src/scholarrag/reranking/__init__.py) |
| 🧭 | **Adaptive retrieval** | A learned router decides per query: **RETRIEVE** from the corpus, answer from **PARAMETRIC** knowledge, or **ABSTAIN** — inspired by Self-RAG, Adaptive-RAG and CRAG | [`adaptive/`](src/scholarrag/adaptive/__init__.py) |
| 📊 | **RAG benchmark** | Declarative, one-factor-at-a-time benchmark of **chunking strategies, embedding models, vector databases and rerankers** with IR metrics, latency, significance tests and auto-generated charts | [`evaluation/`](src/scholarrag/evaluation/benchmark.py) |

**Engineering:** typed config (pydantic v2 + YAML) · pluggable providers (Ollama, OpenAI-compatible, vLLM, Anthropic) · 2026-era open models (Qwen3-Embedding, BGE-M3, ModernBERT rerankers) · CLI (Typer + Rich) · REST API (FastAPI) · Streamlit UI · Docker Compose stack with **Qdrant + Ollama** · CI on GitHub Actions · 26 tests · **runs 100 % offline** by default (no API key needed).

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Ingestion["📥 Ingestion"]
        A1[PDF → Markdown<br/>PyMuPDF4LLM] --> C
        A2[arXiv API] --> C
        A3[JSONL corpus] --> C
        C[Chunker<br/>fixed · recursive · sentence<br/>semantic · section-aware]
    end

    subgraph Index["🗂 Indexes"]
        C --> S[(BM25<br/>inverted index)]
        C --> E[Embedder<br/>Qwen3 · BGE-M3 · E5 · LSA] --> V[(Vector store<br/>FAISS · Qdrant · Chroma)]
    end

    Q([❓ Query]) --> R{🧭 Adaptive<br/>Router}
    R -- parametric --> L
    R -- abstain --> X([🙅 Abstain<br/>with explanation])
    R -- retrieve --> H[🔀 Hybrid search<br/>RRF / convex / DBSF]
    S --> H
    V --> H
    H -->|top-50| RR[🎯 Reranker<br/>cross-encoder / LLM]
    RR -->|top-5| L[🤖 LLM generator<br/>grounded prompt]
    L --> ANS([✅ Answer + citations])
    L -.->|"insufficient evidence"| X

    RR --> PA[🔬 Paper Assistant<br/>extract · compare]
```

### How the adaptive router decides

```mermaid
flowchart TD
    Q[Query] --> F1[Corpus-affinity signals<br/>IDF-weighted vocabulary overlap · BM25 strength<br/>evidence coverage of best chunks · title match]
    Q --> F2[Intent signals<br/>chit-chat · arithmetic · definition · real-time<br/>personal/private · explicit paper reference]
    Q --> F3[Optional LLM self-knowledge probe<br/>"can I answer without documents?"]
    F1 & F2 & F3 --> M[Multinomial logistic regression<br/>trained on labelled queries]
    M --> D1[RETRIEVE<br/>ground in papers]
    M --> D2[PARAMETRIC<br/>skip retrieval → faster, cheaper]
    M --> D3[ABSTAIN<br/>unknowable / private / out of scope]
```

### Hybrid search with Reciprocal Rank Fusion

```mermaid
sequenceDiagram
    participant U as Query
    participant B as BM25
    participant D as Dense (ANN)
    participant F as Fusion
    participant X as Cross-encoder
    U->>B: tokens (stemmed, stop-words removed)
    U->>D: embedding (model-specific instruction prefix)
    B-->>F: ranked list A
    D-->>F: ranked list B
    Note over F: score(d) = Σ wᵢ / (60 + rankᵢ(d))
    F->>X: top-50 candidates
    X-->>U: top-5 reranked passages (query ⨯ passage attention)
```

---

## 📊 Benchmark results

All numbers below are produced by `scholarrag benchmark` on the bundled corpus
(**30 landmark RAG / IR papers, 72 labelled queries**, half of them deliberately **paraphrased** to avoid the papers' wording) and are fully reproducible in ~10 seconds on a laptop CPU.
They use the **offline** backends (BM25, LSA embeddings) so the repository works with zero downloads;
the [neural benchmark](#-neural-benchmark--embeddings--cross-encoder-rerankers) adds Qwen3 / BGE / E5 / ModernBERT embeddings and cross-encoder rerankers.

**Metrics.** Paper-level `nDCG@10`; **passage-level** `MRR@10` and `Evidence@k` — a chunk counts only if it comes from a relevant paper *and* contains the answer — which is far stricter and is what an LLM actually needs.

<table>
<tr>
<td width="50%"><img src="benchmarks/results/figures/retrieval_modes.png" alt="Retrieval modes"></td>
<td width="50%"><img src="benchmarks/results/figures/router_confusion.png" alt="Router confusion matrix"></td>
</tr>
<tr>
<td><img src="benchmarks/results/figures/chunking.png" alt="Chunking"></td>
<td><img src="benchmarks/results/figures/vector_stores.png" alt="Vector stores"></td>
</tr>
</table>

### 🧭 Adaptive retrieval (147 labelled queries, 5-fold cross-validation)

| Router | Accuracy | Macro-F1 | F1 retrieve | F1 parametric | F1 abstain | Retrieval calls saved |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Always retrieve (standard RAG) | 0.558 | 0.239 | 0.716 | 0.000 | 0.000 | 0 % |
| Rule cascade (no training) | 0.878 | 0.855 | 0.920 | 0.857 | 0.787 | 44.9 % |
| **Learned router (logistic regression)** | **0.912** | **0.880** | **0.975** | 0.853 | **0.812** | **45.6 %** |

> The learned router recovers **96 % of answerable questions** while skipping retrieval for almost half of all traffic and refusing unknowable or private questions instead of hallucinating.

### 🔀 Retrieval mode

| Retriever | nDCG@10 | Passage MRR@10 | Evidence@1 | nDCG@10 (lexical q.) | nDCG@10 (paraphrased q.) | p50 latency |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| BM25 | 0.966 | 0.925 | 0.861 | 0.984 | **0.937** | 0.08 ms |
| Dense (LSA) | 0.962 | 0.909 | 0.833 | 0.984 | 0.925 | 0.96 ms |
| Hybrid — RRF | 0.964 | 0.923 | 0.861 | 0.984 | 0.931 | 1.29 ms |
| Hybrid — DBSF | 0.965 | 0.917 | 0.847 | 0.984 | 0.934 | 1.60 ms |
| **Hybrid — convex α = 0.5** | **0.970** | **0.931** | **0.875** | 0.992 | 0.934 | 1.17 ms |
| Hybrid — convex α = 0.7 | **0.972** | 0.922 | 0.861 | **1.000** | 0.925 | 1.21 ms |

### ✂️ Chunking strategy (hybrid RRF retriever)

| Strategy | # chunks | avg words | nDCG@10 | Passage MRR@10 | Evidence@1 | Evidence@3 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Fixed 64 words | 108 | 57 | 0.961 | 0.859 | 0.764 | 0.944 |
| Fixed 128 words | 60 | 98 | 0.965 | 0.927 | 0.861 | 0.986 |
| Fixed 256 words | 31 | 160 | 0.977 | **0.975** | **0.958** | 0.986 |
| Recursive 600 chars | 74 | 74 | 0.959 | 0.879 | 0.778 | 0.986 |
| Recursive 1200 chars | 38 | 134 | **0.979** | 0.961 | 0.931 | 0.986 |
| Sentence window 3/2 | 109 | 60 | 0.954 | 0.847 | 0.750 | 0.931 |
| Semantic (p80 breakpoints) | 68 | 72 | 0.953 | 0.876 | 0.792 | 0.958 |
| **Section-aware 900 chars** | 62 | 79 | 0.964 | 0.923 | 0.861 | 0.972 |

### 🗄 Vector databases (identical embeddings, top-10)

| Store | Build (ms) | Query p50 | Query p95 | Recall vs. exact@10 |
|---|:-:|:-:|:-:|:-:|
| NumPy (brute force) | 0.002 | 0.007 ms | 0.008 ms | 1.000 |
| FAISS Flat-IP | 0.12 | 0.009 ms | 0.015 ms | 1.000 |
| FAISS HNSW | 0.88 | 0.018 ms | 0.025 ms | 1.000 |
| Qdrant (in-process) | 2.19 | 0.138 ms | 0.189 ms | 1.000 |
| Chroma (in-memory) | 10.34 | 1.587 ms | 1.894 ms | 1.000 |

<details>
<summary><b>🔎 What the results say (click)</b></summary>

1. **Paraphrased queries are the hard case.** Every retriever loses roughly 5–6 nDCG points when the question avoids the paper's vocabulary — the classic *vocabulary mismatch* problem. Cross-encoders close most of this gap (see the neural benchmark).
2. **Hybrid fusion is the safest default.** The best configurations are hybrids, and none of the hybrids is significantly worse than BM25 (paired permutation test, all p > 0.2), while a single retriever can fail badly on the other query type. With a small, title-rich corpus BM25 is already strong — consistent with the BEIR finding that BM25 is a hard-to-beat zero-shot baseline.
3. **Chunk size matters more than chunking cleverness.** Passage-level MRR varies from 0.85 to 0.98 across strategies, mostly driven by chunk length; *larger chunks contain the answer more often but cost more LLM context*. Section-aware chunking offers a strong quality-per-context-word trade-off and never cuts a sentence mid-section.
4. **Vector DB choice is about operations, not quality** at this scale: all stores return exactly the same neighbours; latency differs by two orders of magnitude (in-process FAISS vs. client/server-style APIs). Qdrant and Chroma buy you persistence, filtering and horizontal scaling.
5. **A feature-based reranker cannot beat a hybrid retriever that already uses the same lexical signals** — the lexical reranker is slightly worse. Reranking pays off when the reranker sees *something new*: full query–passage attention — the neural benchmark shows cross-encoders adding up to +6 points of passage MRR.
6. **Adaptive retrieval is a large, cheap win**: a 17-feature linear model adds +35 points of accuracy over always-retrieve RAG and saves ~45 % of retrieval calls.

</details>

Full tables, CSVs and raw JSON: [`benchmarks/results/`](benchmarks/results/REPORT.md).

### 🧠 Neural benchmark — embeddings & cross-encoder rerankers

Run on a GitHub Actions CPU runner by the [`neural-benchmark`](.github/workflows/neural-benchmark.yml) workflow
(same corpus, same queries; full report in [`benchmarks/results_neural/`](benchmarks/results_neural/REPORT.md)).

<table>
<tr>
<td width="50%"><img src="benchmarks/results_neural/figures/rerankers.png" alt="Neural rerankers"></td>
<td width="50%"><img src="benchmarks/results_neural/figures/embeddings.png" alt="Neural embeddings"></td>
</tr>
</table>

**🎯 Rerankers** (hybrid RRF top-30 → reranked top-10)

| Reranker | nDCG@10 | Passage MRR@10 | Evidence@1 | Δ nDCG vs. BM25 | p-value | CPU latency / query |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| none (hybrid RRF) | 0.965 | 0.917 | 0.861 | −0.001 | 0.90 | <0.1 ms |
| lexical (offline features) | 0.956 | 0.905 | 0.833 | −0.010 | 0.25 | 1 ms |
| ms-marco-MiniLM-L6 | 0.989 | 0.963 | 0.944 | +0.022 | 0.06 | 0.4 s |
| bge-reranker-base | 0.981 | 0.925 | 0.875 | +0.015 | 0.34 | 3.4 s |
| bge-reranker-v2-m3 | 0.994 | 0.949 | 0.903 | +0.027 | 0.07 | 12.0 s |
| **gte-reranker-modernbert-base** | **1.000** | **0.979** | **0.958** | **+0.034** | **0.017** | 4.0 s |

**🧬 Embedding models** (dense-only retrieval)

| Embedder | Dim | nDCG@10 | Passage MRR@10 | Recall@5 | nDCG@10 (paraphrased) | Query latency (CPU) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| LSA (offline, corpus-fitted) | 61 | 0.962 | **0.909** | 0.971 | 0.925 | 0.7 ms |
| all-MiniLM-L6-v2 | 384 | 0.891 | 0.812 | 0.964 | 0.864 | 5 ms |
| bge-small-en-v1.5 | 384 | 0.921 | 0.858 | 0.941 | 0.850 | 11 ms |
| e5-large-v2 | 1024 | 0.939 | 0.876 | 0.978 | 0.885 | 130 ms |
| gte-modernbert-base | 768 | 0.939 | 0.865 | 0.992 | 0.921 | 23 ms |
| bge-m3 | 1024 | 0.948 | 0.894 | 0.995 | 0.910 | 125 ms |
| **Qwen3-Embedding-0.6B** | 1024 | **0.966** | 0.868 | **0.997** | **0.937** | 86 ms |

**Takeaways.**
1. **Cross-encoders deliver the largest single quality gain in the pipeline**: the ModernBERT reranker lifts passage-level MRR from 0.917 to **0.979** and puts the answer-bearing passage at rank 1 for **95.8 %** of queries — the only improvement over BM25 that is statistically significant (p = 0.017). The 22M-parameter MiniLM recovers about three-quarters of that gain at a tenth of the latency.
2. **Qwen3-Embedding-0.6B is the strongest embedder**, best on paper-level nDCG, Recall@5 and paraphrased queries; among dense models, newer generations (Qwen3, BGE-M3, ModernBERT) clearly beat older ones (MiniLM, BGE-small).
3. **On a small, homogeneous corpus, a corpus-fitted LSA model is a surprisingly strong baseline** — a useful reminder to benchmark on *your* data before paying for large models.
4. **Recommended production stack:** hybrid BM25 + Qwen3-Embedding → `gte-reranker-modernbert-base` on the top 30 → LLM, with the adaptive router in front ([`configs/neural.yaml`](configs/neural.yaml)).

Re-run it any time from **Actions → Neural benchmark → Run workflow**, or locally with `make benchmark-neural`.

---

## 🚀 Quick start

```bash
git clone https://github.com/Deniznmm/advanced-rag-system.git
cd advanced-rag-system
pip install -e ".[stores,api,pdf,dev]"     # add ",neural,ui" (or "[all]") for neural models + Streamlit

scholarrag ask "Where should the most relevant passage go in a long prompt?"
scholarrag benchmark                        # reproduces every table above in ~10 s
pytest -q                                   # 26 tests
```

Plug in a real LLM (any one of these):

```bash
export SCHOLARRAG_LLM_PROVIDER=ollama   SCHOLARRAG_LLM_MODEL=qwen3:8b          # local, free
export SCHOLARRAG_LLM_PROVIDER=openai   OPENAI_API_KEY=...  SCHOLARRAG_LLM_MODEL=gpt-4.1-mini
export SCHOLARRAG_LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... SCHOLARRAG_LLM_MODEL=claude-sonnet-5-5
```

> Without a provider, ScholarRAG uses a deterministic **extractive** generator that quotes the best evidence sentences with citations — so every feature works in CI and offline.

---

## 🛠 Usage

### Python API

```python
from scholarrag import ScholarRAG, ScholarRAGConfig
from scholarrag.ingestion import load_jsonl, load_pdf
from scholarrag.research import PaperAssistant

cfg = ScholarRAGConfig.from_yaml("configs/neural.yaml")      # or ScholarRAGConfig() for offline defaults
rag = ScholarRAG(cfg).index(load_jsonl("data/corpus/papers.jsonl") + [load_pdf("my_paper.pdf")])

ans = rag.answer("Which methods decide adaptively when to retrieve?")
print(ans.decision, ans.confidence)      # e.g. RetrievalDecision.RETRIEVE 0.96
print(ans.answer)                        # grounded answer with [1][3] citations
print(ans.citations, ans.timings_ms)     # chunk ids + per-stage latency

assistant = PaperAssistant(rag)
assistant.search_papers("evaluating faithfulness of RAG answers", k=3)
assistant.extract("asai2024selfrag")     # -> PaperInsights(methods=[...], datasets=[...], metrics=[...], limitations=[...])
print(assistant.compare(query="adaptive retrieval", k=4)["table_markdown"])
```

### CLI

```text
$ scholarrag compare asai2024selfrag jeong2024adaptiverag yan2024crag jiang2023flare
```

| Paper | Year | Methods | Datasets | Metrics | Key limitation |
|---|---|---|---|---|---|
| **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection** | 2024 | Self-RAG, ISREL, ISSUP | ARC-Challenge, Biography, PubHealth | citation precision, citation recall, FactScore | Training requires a critic and a large corpus of reflection-annotated data… |
| **Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity** | 2024 | Adaptive-RAG | Natural Questions, 2WikiMultiHopQA, TriviaQA | exact match, accuracy, F1 | The complexity classifier is small and its automatically derived labels are noisy… |
| **Corrective Retrieval Augmented Generation** | 2024 | CRAG, Self-RAG | ARC-Challenge, Biography, PubHealth | FactScore, accuracy | Quality depends on the external retrieval evaluator, which must be fine-tuned… |
| **Active Retrieval Augmented Generation** | 2023 | FLARE, Forward-Looking | 2WikiMultiHopQA, StrategyQA, WikiAsp | ROUGE, EM, F1 | Token probabilities are only an imperfect proxy for factual uncertainty… |

<sub>Output of the offline rule-based extractor; with an LLM provider configured, extraction switches to schema-constrained JSON generation.</sub>

| Command | Purpose |
|---|---|
| `scholarrag ask "<question>" [--show-context] [--json]` | Adaptive, cited question answering |
| `scholarrag search "<query>" -k 5` | Paper-level search |
| `scholarrag extract <paper-id>` | Structured insights (JSON) |
| `scholarrag compare <id> <id> …` / `--query "<topic>"` | Method comparison table + synthesis |
| `scholarrag arxiv "<query>" --max-results 50` | Build a corpus from arXiv |
| `scholarrag benchmark [--config …] [--only retrieval]` | Run the benchmark |
| `scholarrag serve` | Start the REST API |

### REST API

```bash
scholarrag serve        # http://localhost:8000/docs  (interactive Swagger UI)
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How does ColBERTv2 compress its index?"}'
```

`GET /health` · `POST /ask` · `POST /retrieve` · `POST /papers/search` · `GET /papers/{id}/insights` · `POST /papers/compare`

### Web UI & Docker

```bash
streamlit run app/streamlit_app.py           # Ask · Search · Compare · Benchmark tabs
docker compose up -d                         # API + Qdrant + Ollama
docker compose exec ollama ollama pull qwen3:8b
```

---

## ⚙️ Configuration

Every component is selected by a short spec string, so experiments are a YAML edit away:

```yaml
chunking:  {strategy: section, params: {chunk_size: 1200, overlap: 150}}
retrieval: {mode: hybrid, embedder: st:qwen3-embedding-0.6b, vector_store: qdrant, fusion: rrf, top_k: 6}
reranker:  {model: ce:gte-reranker-modernbert-base, candidate_k: 30}
router:    {enabled: true, use_llm_probe: true}
llm:       {provider: ollama, model: qwen3:8b}
```

| Component | Options |
|---|---|
| Chunkers | `fixed` · `recursive` · `sentence` · `semantic` (embedding breakpoints) · `section` (structure-aware) |
| Embedders | `lsa` · `hashing` · `st:<any HF model>` with curated presets (`qwen3-embedding-0.6b`, `bge-m3`, `e5-large-v2`, `multilingual-e5-large-instruct`, `nomic-embed-text-v1.5`, `gte-modernbert-base`, …) · `openai:<model>` (OpenAI, Ollama, vLLM, TEI) |
| Vector stores | `numpy` · `faiss` · `faiss-hnsw` · `chroma` · `qdrant` (in-process or server) |
| Fusion | `rrf` · `convex` (α) · `dbsf` |
| Rerankers | `none` · `lexical` · `llm` · `ce:bge-reranker-v2-m3` · `ce:gte-reranker-modernbert-base` · `ce:jina-reranker-v2` · `ce:ms-marco-minilm-l6` · any HF cross-encoder |
| LLMs | `offline` · `ollama` · `openai` · `vllm` · `openrouter` · `groq` · `anthropic` |

Embedding presets store each model's **query / document instruction prefixes** (e.g. `query:` / `passage:` for E5, task instructions for Qwen3) — getting these wrong silently costs several nDCG points.

---

## 🧪 Evaluation methodology

- **Corpus** — 30 structured summaries of landmark RAG / IR papers (RAG, DPR, ColBERT/v2, BM25, BEIR, monoBERT, RRF, HyDE, Contriever, Self-RAG, Adaptive-RAG, CRAG, FLARE, PopQA, Lost-in-the-Middle, RAGAS, ARES, MTEB, E5, BGE-M3, RAPTOR, GraphRAG, SPLADE, RankGPT, Dense-X, Atlas, REALM, IRCoT, …), written for this project with *abstract / method / experiments / results / limitations* sections.
- **Retrieval QA set** — 72 queries with gold paper ids and an answer key phrase; `type ∈ {lexical, paraphrase}` enables the vocabulary-mismatch analysis; multi-paper questions test recall.
- **Router set** — 147 queries labelled `retrieve` / `parametric` / `abstain` (out-of-corpus specifics, private data, future events, real-time information).
- **Metrics** — nDCG@10, MRR@10, MAP@10, Recall/Hit@k, passage-level MRR and Evidence@k, p50/p95 latency, accuracy / macro-F1 / confusion matrices for routing, lexical faithfulness and token-F1 for generation.
- **Statistics** — paired two-sided permutation tests (10 000 resamples) against BM25.
- **Rigor** — one factor varied per experiment; unavailable models are reported as *skipped*, never silently dropped.

Regenerate the data with `make data`; add your own corpus by pointing `corpus:` and `qa:` at new JSONL files.

---

## 📁 Project structure

```text
advanced-rag-system/
├── src/scholarrag/
│   ├── pipeline.py            # ScholarRAG: route → retrieve → rerank → generate (+ save/load)
│   ├── config.py              # pydantic v2 + YAML configuration
│   ├── chunking/              # fixed · recursive · sentence · semantic · section-aware
│   ├── embeddings/            # Sentence-Transformers presets · OpenAI-compatible · offline LSA/hashing
│   ├── vectorstores/          # NumPy · FAISS (flat/HNSW) · Chroma · Qdrant
│   ├── retrieval/             # BM25 · dense · hybrid (RRF / convex / DBSF)
│   ├── reranking/             # cross-encoders · LLM listwise · lexical · MMR
│   ├── adaptive/              # retrieve / parametric / abstain router
│   ├── research/              # paper search · insight extraction · method comparison
│   ├── generation/            # LLM providers + versioned prompts
│   ├── ingestion/             # PDF (PyMuPDF4LLM) · arXiv API · JSONL
│   ├── evaluation/            # metrics · benchmark runner · report & figures
│   ├── api/server.py          # FastAPI service
│   └── cli.py                 # Typer CLI
├── app/streamlit_app.py       # interactive demo
├── configs/                   # default · neural · benchmark · benchmark_neural
├── data/corpus · data/eval    # papers + labelled query sets
├── benchmarks/results/        # REPORT.md · CSV · JSON · figures/
├── tests/                     # 26 pytest tests
├── scripts/                   # corpus & eval-set builders
├── Dockerfile · docker-compose.yml · Makefile
└── .github/workflows/         # CI + neural benchmark
```

---

## 🗺 Roadmap

- [ ] Multi-hop retrieval (IRCoT-style iterative retrieval) as a fourth router decision
- [ ] Query rewriting: HyDE and multi-query expansion
- [ ] ColBERT / BGE-M3 multi-vector late-interaction retrieval
- [ ] LLM-judge generation metrics (faithfulness, answer relevance) alongside lexical proxies
- [ ] GraphRAG-style entity graph for corpus-level "global" questions

## 📚 References

Lewis et al. 2020 (RAG) · Karpukhin et al. 2020 (DPR) · Robertson & Zaragoza 2009 (BM25) · Cormack et al. 2009 (RRF) ·
Nogueira & Cho 2019 (monoBERT) · Khattab & Zaharia 2020 (ColBERT) · Thakur et al. 2021 (BEIR) · Asai et al. 2024 (Self-RAG) ·
Jeong et al. 2024 (Adaptive-RAG) · Yan et al. 2024 (CRAG) · Mallen et al. 2023 (PopQA / adaptive retrieval) ·
Liu et al. 2024 (Lost in the Middle) · Sun et al. 2023 (RankGPT) · Chen et al. 2024 (BGE-M3) · Es et al. 2024 (RAGAS).

## 📝 Citation

```bibtex
@software{noormohammadzadehmaleki2026scholarrag,
  author = {NoorMohammadzadehMaleki, Deniz},
  title  = {ScholarRAG: An Advanced, Benchmark-Driven RAG System for Scientific Literature},
  year   = {2026},
  url    = {https://github.com/Deniznmm/advanced-rag-system}
}
```

## 👤 Author

**Deniz NoorMohammadzadehMaleki** — LLM / AI engineer, researching uncertainty and reasoning in large language models.
Department of Computer Engineering, Islamic Azad University, Tehran.
GitHub: [@Deniznmm](https://github.com/Deniznmm)

<p align="center"><sub>MIT License · Built with Python, FAISS, Qdrant, Sentence-Transformers, FastAPI and Streamlit</sub></p>
