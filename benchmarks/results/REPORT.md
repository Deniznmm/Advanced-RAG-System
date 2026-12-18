# Benchmark report

Corpus: **30 papers**, **72 labelled queries**, top-k = 10. Python 3.13.18.

## Chunking

| name | n_chunks | avg_words | ndcg@10 | passage_mrr@10 | evidence@1 | evidence@3 |
|---|---|---|---|---|---|---|
| fixed-64w | 108 | 57.120 | 0.961 | 0.859 | 0.764 | 0.944 |
| fixed-128w | 60 | 98.017 | 0.965 | 0.927 | 0.861 | 0.986 |
| fixed-256w | 31 | 160.290 | 0.977 | 0.975 | 0.958 | 0.986 |
| recursive-600c | 74 | 73.919 | 0.959 | 0.879 | 0.778 | 0.986 |
| recursive-1200c | 38 | 133.605 | 0.979 | 0.961 | 0.931 | 0.986 |
| sentence-3/2 | 109 | 59.560 | 0.954 | 0.847 | 0.750 | 0.931 |
| semantic-p80 | 68 | 72.368 | 0.953 | 0.876 | 0.792 | 0.958 |
| section-900c | 62 | 79.371 | 0.964 | 0.923 | 0.861 | 0.972 |

## Embeddings

| name | dim | ndcg@10 | passage_mrr@10 | recall@5 | ndcg@10[paraphrase] | latency_p50_ms |
|---|---|---|---|---|---|---|
| hashing | 1024 | 0.882 | 0.783 | 0.950 | 0.800 | 0.066 |
| lsa | 61 | 0.962 | 0.909 | 0.971 | 0.925 | 0.873 |

Skipped (model not available in this environment):

- `st:all-minilm-l6-v2` — ImportError: pip install 'scholarrag[neural]' to use neural embedders
- `st:bge-small-en-v1.5` — ImportError: pip install 'scholarrag[neural]' to use neural embedders
- `st:e5-large-v2` — ImportError: pip install 'scholarrag[neural]' to use neural embedders
- `st:bge-m3` — ImportError: pip install 'scholarrag[neural]' to use neural embedders
- `st:qwen3-embedding-0.6b` — ImportError: pip install 'scholarrag[neural]' to use neural embedders

## Retrieval

| name | ndcg@10 | passage_mrr@10 | evidence@1 | recall@5 | ndcg@10[lexical] | ndcg@10[paraphrase] | latency_p50_ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.966 | 0.925 | 0.861 | 0.985 | 0.984 | 0.937 | 0.081 |
| dense-lsa | 0.962 | 0.909 | 0.833 | 0.971 | 0.984 | 0.925 | 0.964 |
| hybrid-rrf | 0.964 | 0.923 | 0.861 | 0.985 | 0.984 | 0.931 | 1.290 |
| hybrid-dbsf | 0.965 | 0.917 | 0.847 | 0.985 | 0.984 | 0.934 | 1.599 |
| convex alpha=0.0 | 0.966 | 0.924 | 0.861 | 0.985 | 0.984 | 0.936 | 1.231 |
| convex alpha=0.3 | 0.966 | 0.924 | 0.861 | 0.985 | 0.984 | 0.936 | 1.000 |
| convex alpha=0.5 | 0.970 | 0.931 | 0.875 | 0.985 | 0.992 | 0.934 | 1.166 |
| convex alpha=0.7 | 0.972 | 0.922 | 0.861 | 0.971 | 1.000 | 0.925 | 1.214 |
| convex alpha=1.0 | 0.962 | 0.909 | 0.833 | 0.971 | 0.984 | 0.925 | 1.161 |

## Vector Stores

| name | index_ms | query_p50_ms | query_p95_ms | recall_vs_exact@10 | ndcg@10 |
|---|---|---|---|---|---|
| numpy | 0.002 | 0.007 | 0.008 | 1.000 | 0.962 |
| faiss-flat | 0.119 | 0.009 | 0.015 | 1.000 | 0.962 |
| faiss-hnsw | 0.877 | 0.018 | 0.025 | 1.000 | 0.962 |
| chroma | 10.341 | 1.587 | 1.894 | 1.000 | 0.962 |
| qdrant | 2.186 | 0.138 | 0.189 | 1.000 | 0.962 |

## Rerankers

| name | ndcg@10 | passage_mrr@10 | evidence@1 | recall@5 | latency_p50_ms |
|---|---|---|---|---|---|
| none | 0.964 | 0.923 | 0.861 | 0.985 | 0.017 |
| lexical | 0.948 | 0.896 | 0.819 | 0.985 | 1.381 |

Skipped (model not available in this environment):

- `ce:ms-marco-minilm-l6` — ImportError: pip install 'scholarrag[neural]' to use cross-encoder rerankers
- `ce:bge-reranker-v2-m3` — ImportError: pip install 'scholarrag[neural]' to use cross-encoder rerankers
- `ce:gte-reranker-modernbert-base` — ImportError: pip install 'scholarrag[neural]' to use cross-encoder rerankers

## Router

| name | accuracy | macro_f1 | f1[retrieve] | f1[parametric] | f1[abstain] | retrieval_calls_saved |
|---|---|---|---|---|---|---|
| always-retrieve | 0.558 | 0.239 | 0.716 | 0.000 | 0.000 | 0.000 |
| rule-cascade | 0.878 | 0.855 | 0.920 | 0.857 | 0.787 | 0.449 |
| learned-logreg (5-fold CV) | 0.912 | 0.880 | 0.975 | 0.853 | 0.812 | 0.456 |

## Significance vs. BM25 (paired permutation test, nDCG@10)

| system | delta_ndcg@10 | p_value |
|---|---|---|
| ret:dense-lsa | -0.005 | 0.717 |
| ret:hybrid-rrf | -0.002 | 0.248 |
| ret:hybrid-dbsf | -0.001 | 0.496 |
| ret:convex alpha=0.0 | -0.001 | 1.000 |
| ret:convex alpha=0.3 | -0.001 | 1.000 |
| ret:convex alpha=0.5 | 0.004 | 1.000 |
| ret:convex alpha=0.7 | 0.006 | 0.511 |
| ret:convex alpha=1.0 | -0.005 | 0.717 |
| rerank:none | -0.002 | 0.248 |
| rerank:lexical | -0.019 | 0.101 |
