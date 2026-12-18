# Benchmark report

Corpus: **30 papers**, **72 labelled queries**, top-k = 10. Python 3.12.16.

## Embeddings

| name | dim | ndcg@10 | passage_mrr@10 | recall@5 | ndcg@10[paraphrase] | latency_p50_ms |
|---|---|---|---|---|---|---|
| lsa | 61 | 0.962 | 0.909 | 0.971 | 0.925 | 0.701 |
| st:all-minilm-l6-v2 | 384 | 0.891 | 0.812 | 0.964 | 0.864 | 5.202 |
| st:bge-small-en-v1.5 | 384 | 0.921 | 0.858 | 0.941 | 0.850 | 10.687 |
| st:e5-large-v2 | 1024 | 0.939 | 0.876 | 0.978 | 0.885 | 130.164 |
| st:gte-modernbert-base | 768 | 0.939 | 0.865 | 0.992 | 0.921 | 23.233 |
| st:bge-m3 | 1024 | 0.948 | 0.894 | 0.995 | 0.910 | 124.977 |
| st:qwen3-embedding-0.6b | 1024 | 0.966 | 0.868 | 0.997 | 0.937 | 86.491 |

## Retrieval

| name | ndcg@10 | passage_mrr@10 | evidence@1 | recall@5 | ndcg@10[lexical] | ndcg@10[paraphrase] | latency_p50_ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.966 | 0.925 | 0.861 | 0.985 | 0.984 | 0.937 | 0.077 |
| dense-bge-small | 0.921 | 0.858 | 0.778 | 0.941 | 0.963 | 0.850 | 10.723 |
| hybrid-rrf | 0.965 | 0.917 | 0.861 | 0.979 | 0.977 | 0.944 | 10.914 |
| hybrid-dbsf | 0.968 | 0.913 | 0.847 | 0.992 | 0.979 | 0.950 | 11.168 |
| convex alpha=0.3 | 0.967 | 0.909 | 0.833 | 0.978 | 0.984 | 0.938 | 10.805 |
| convex alpha=0.5 | 0.972 | 0.919 | 0.861 | 0.992 | 0.987 | 0.945 | 10.896 |
| convex alpha=0.7 | 0.964 | 0.908 | 0.847 | 0.964 | 0.977 | 0.943 | 10.848 |

## Rerankers

| name | ndcg@10 | passage_mrr@10 | evidence@1 | recall@5 | latency_p50_ms |
|---|---|---|---|---|---|
| none | 0.965 | 0.917 | 0.861 | 0.979 | 0.023 |
| lexical | 0.956 | 0.905 | 0.833 | 0.961 | 1.023 |
| ce:ms-marco-minilm-l6 | 0.989 | 0.963 | 0.944 | 0.995 | 406.525 |
| ce:bge-reranker-base | 0.981 | 0.925 | 0.875 | 1.000 | 3403.539 |
| ce:bge-reranker-v2-m3 | 0.994 | 0.949 | 0.903 | 1.000 | 12047.244 |
| ce:gte-reranker-modernbert-base | 1.000 | 0.979 | 0.958 | 1.000 | 4039.096 |

## Router

| name | accuracy | macro_f1 | f1[retrieve] | f1[parametric] | f1[abstain] | retrieval_calls_saved |
|---|---|---|---|---|---|---|
| always-retrieve | 0.558 | 0.239 | 0.716 | 0.000 | 0.000 | 0.000 |
| rule-cascade | 0.878 | 0.855 | 0.920 | 0.857 | 0.787 | 0.449 |
| learned-logreg (5-fold CV) | 0.912 | 0.880 | 0.975 | 0.853 | 0.812 | 0.456 |

## Significance vs. BM25 (paired permutation test, nDCG@10)

| system | delta_ndcg@10 | p_value |
|---|---|---|
| ret:dense-bge-small | -0.045 | 0.024 |
| ret:hybrid-rrf | -0.001 | 0.901 |
| ret:hybrid-dbsf | 0.002 | 0.691 |
| ret:convex alpha=0.3 | 0.000 | 1.000 |
| ret:convex alpha=0.5 | 0.005 | 0.488 |
| ret:convex alpha=0.7 | -0.002 | 0.858 |
| rerank:none | -0.001 | 0.901 |
| rerank:lexical | -0.010 | 0.250 |
| rerank:ce:ms-marco-minilm-l6 | 0.022 | 0.063 |
| rerank:ce:bge-reranker-base | 0.015 | 0.336 |
| rerank:ce:bge-reranker-v2-m3 | 0.027 | 0.073 |
| rerank:ce:gte-reranker-modernbert-base | 0.034 | 0.017 |
