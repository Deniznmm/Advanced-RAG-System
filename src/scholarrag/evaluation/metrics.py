"""Retrieval, generation and routing metrics."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from scholarrag.text import split_sentences, tokenize


def dedup_docs(ranked_doc_ids: list[str]) -> list[str]:
    """Collapse a chunk ranking into a paper ranking (first occurrence wins)."""
    return list(dict.fromkeys(ranked_doc_ids))


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k


def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def mrr(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg else 0.0


def average_precision(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    hits, total = 0, 0.0
    for i, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k) if relevant else 0.0


def answer_in_context(chunk_texts: list[str], answer: str, k: int) -> float:
    """Evidence recall: does any top-k chunk literally contain the answer key phrase?"""
    a = answer.lower()
    return 1.0 if any(a in t.lower() for t in chunk_texts[:k]) else 0.0


def retrieval_metrics(chunk_doc_ids: list[str], chunk_texts: list[str], relevant: set[str],
                      answer: str | None = None, ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, float]:
    docs = dedup_docs(chunk_doc_ids)
    out = {f"recall@{k}": recall_at_k(docs, relevant, k) for k in ks}
    out.update({f"hit@{k}": hit_at_k(docs, relevant, k) for k in ks})
    out["mrr@10"] = mrr(docs, relevant, 10)
    out["ndcg@10"] = ndcg_at_k(docs, relevant, 10)
    out["map@10"] = average_precision(docs, relevant, 10)
    if answer:
        # Passage-level evaluation: a chunk is relevant only if it comes from a relevant paper
        # AND contains the answer key phrase. Much stricter than paper-level relevance.
        a = answer.lower()
        gold = [d in relevant and a in t.lower() for d, t in zip(chunk_doc_ids, chunk_texts)]
        first = next((i for i, g in enumerate(gold[:10], start=1) if g), None)
        out["passage_mrr@10"] = 1.0 / first if first else 0.0
        for k in (1, 3, 5):
            out[f"evidence@{k}"] = 1.0 if any(gold[:k]) else 0.0
    return out


def token_f1(prediction: str, reference: str) -> float:
    p, r = tokenize(prediction), tokenize(reference)
    common = Counter(p) & Counter(r)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(r)
    return 2 * prec * rec / (prec + rec)


def lexical_faithfulness(answer: str, contexts: list[str], threshold: float = 0.6) -> float:
    """Share of answer sentences whose content words are mostly present in the retrieved context.

    A cheap, deterministic proxy for RAGAS-style faithfulness (use an LLM judge for production).
    """
    ctx = set(tokenize(" ".join(contexts)))
    sents = [re.sub(r"\[\d+\]", "", s) for s in split_sentences(answer)]
    scored = [len(set(tokenize(s)) & ctx) / max(len(set(tokenize(s))), 1) for s in sents if tokenize(s)]
    return float(np.mean([s >= threshold for s in scored])) if scored else 0.0


def classification_report(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    idx = {lab: i for i, lab in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    per = {}
    for lab, i in idx.items():
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i, :].sum() - cm[i, i]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[lab] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                    "support": int(cm[i, :].sum())}
    acc = float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0
    return {"accuracy": acc, "macro_f1": float(np.mean([v["f1"] for v in per.values()])),
            "per_class": per, "confusion_matrix": cm.tolist(), "labels": labels}
