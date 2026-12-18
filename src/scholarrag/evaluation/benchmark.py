"""Declarative benchmark of RAG components.

Six experiments, each varying one factor while holding the rest at the defaults:

1. ``chunking``       chunking strategy / size
2. ``embeddings``     embedding model (dense retrieval only)
3. ``retrieval``      BM25 vs dense vs hybrid fusion variants
4. ``vector_stores``  index build time, query latency and exactness vs brute force
5. ``rerankers``      second-stage rerankers on top of the hybrid retriever
6. ``router``         adaptive retrieval decision accuracy (cross-validated)

Neural configurations (Sentence-Transformers models, cross-encoders) are attempted and
reported as *skipped* -- never silently dropped -- when their models are unavailable.
"""

from __future__ import annotations

import csv
import json
import platform
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scholarrag.adaptive import AdaptiveRouter, load_router_dataset
from scholarrag.chunking import get_chunker
from scholarrag.embeddings import get_embedder
from scholarrag.evaluation.metrics import classification_report, retrieval_metrics
from scholarrag.ingestion import load_jsonl
from scholarrag.reranking import get_reranker
from scholarrag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from scholarrag.schema import Chunk, RetrievalDecision
from scholarrag.vectorstores import NumpyStore, get_vector_store

HEADLINE = ("ndcg@10", "passage_mrr@10", "evidence@1", "evidence@3")


@dataclass
class QAItem:
    qid: str
    query: str
    relevant: set[str]
    answer: str
    type: str


def load_qa(path: str | Path) -> list[QAItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            items.append(QAItem(r["qid"], r["query"], set(r["relevant"]), r.get("answer", ""), r.get("type", "")))
    return items


def paired_permutation_test(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> float:
    """Two-sided paired randomisation test on per-query scores (Smucker et al., 2007)."""
    rng = np.random.default_rng(seed)
    diff = a - b
    observed = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, diff.size))
    return float((np.abs((signs * diff).mean(axis=1)) >= observed - 1e-12).mean())


@dataclass
class Benchmark:
    config: dict[str, Any]
    out_dir: Path
    results: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    _chunk_cache: dict[str, list[Chunk]] = field(default_factory=dict)
    _per_query: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path, out_dir: str | Path | None = None) -> Benchmark:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(cfg, Path(out_dir or cfg.get("output_dir", "benchmarks/results")))

    def __post_init__(self) -> None:
        self.docs = load_jsonl(self.config["corpus"])
        self.qa = load_qa(self.config["qa"])
        self.top_k = int(self.config.get("top_k", 10))
        self.defaults = self.config.get("defaults", {})

    # ------------------------------------------------------------------ helpers
    def _chunks(self, name: str, params: dict[str, Any], embedder=None) -> list[Chunk]:
        key = f"{name}:{json.dumps(params, sort_keys=True)}:{getattr(embedder, 'name', '')}"
        if key not in self._chunk_cache:
            self._chunk_cache[key] = get_chunker(name, embedder=embedder, **params).split_many(self.docs)
        return self._chunk_cache[key]

    def _default_chunks(self) -> list[Chunk]:
        return self._chunks(self.defaults.get("chunker", "section"), self.defaults.get("chunker_params", {}))

    def _evaluate(self, label: str, retrieve_fn, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        per_query, lat, by_type = [], [], {}
        for item in self.qa:
            t0 = time.perf_counter()
            hits = retrieve_fn(item.query)
            lat.append((time.perf_counter() - t0) * 1000)
            m = retrieval_metrics([h.chunk.doc_id for h in hits], [h.chunk.text for h in hits],
                                  item.relevant, item.answer)
            per_query.append(m)
            by_type.setdefault(item.type, []).append(m["ndcg@10"])
        row: dict[str, Any] = {"config": label, "status": "ok"}
        for key in per_query[0]:
            row[key] = float(np.mean([m[key] for m in per_query]))
        for t, vals in by_type.items():
            row[f"ndcg@10[{t}]"] = float(np.mean(vals))
        row["latency_p50_ms"] = float(np.percentile(lat, 50))
        row["latency_p95_ms"] = float(np.percentile(lat, 95))
        self._per_query[label] = np.array([m["ndcg@10"] for m in per_query])
        if extra:
            row.update(extra)
        return row

    @staticmethod
    def _skipped(label: str, err: Exception) -> dict[str, Any]:
        return {"config": label, "status": "skipped", "reason": f"{type(err).__name__}: {str(err)[:160]}"}

    def _dense(self, chunks: list[Chunk], embedder_spec: str, store: str = "numpy"):
        emb = get_embedder(embedder_spec)
        r = DenseRetriever(emb, get_vector_store(store))
        t0 = time.perf_counter()
        r.index(chunks)
        return r, (time.perf_counter() - t0) * 1000

    def _hybrid(self, chunks: list[Chunk], **kw: Any) -> HybridRetriever:
        h = HybridRetriever(BM25Retriever(), DenseRetriever(get_embedder(kw.pop("embedder",
                            self.defaults.get("embedder", "lsa"))), NumpyStore()), **kw)
        h.index(chunks)
        return h

    # ------------------------------------------------------------------ experiments
    def run_chunking(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for s in specs:
            try:
                emb = get_embedder(self.defaults.get("embedder", "lsa")) if s["chunker"] == "semantic" else None
                if emb is not None:
                    emb.fit([d.text for d in self.docs])
                chunks = self._chunks(s["chunker"], s.get("params", {}), emb)
                r = self._hybrid(chunks)
                avg_words = float(np.mean([len(c.text.split()) for c in chunks]))
                rows.append(self._evaluate(f"chunk:{s['name']}", lambda q, r=r: r.retrieve(q, self.top_k),
                                           {"name": s["name"], "n_chunks": len(chunks), "avg_words": avg_words}))
            except Exception as e:  # noqa: BLE001
                rows.append(self._skipped(s["name"], e))
        return rows

    def run_embeddings(self, specs: list[str]) -> list[dict[str, Any]]:
        chunks, rows = self._default_chunks(), []
        for spec in specs:
            try:
                r, t_index = self._dense(chunks, spec)
                rows.append(self._evaluate(f"emb:{spec}", lambda q, r=r: r.retrieve(q, self.top_k),
                                           {"name": spec, "dim": r.embedder.dim, "index_ms": t_index}))
            except Exception as e:  # noqa: BLE001
                rows.append(self._skipped(spec, e))
        return rows

    def run_retrieval(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        chunks, rows = self._default_chunks(), []
        bm25 = BM25Retriever()
        bm25.index(chunks)
        for s in specs:
            name = s["name"]
            try:
                if s["mode"] == "bm25":
                    r = bm25
                elif s["mode"] == "dense":
                    r, _ = self._dense(chunks, s.get("embedder", self.defaults.get("embedder", "lsa")))
                else:
                    r = self._hybrid(chunks, fusion=s.get("fusion", "rrf"), alpha=s.get("alpha", 0.5),
                                     embedder=s.get("embedder", self.defaults.get("embedder", "lsa")))
                rows.append(self._evaluate(f"ret:{name}", lambda q, r=r: r.retrieve(q, self.top_k), {"name": name}))
            except Exception as e:  # noqa: BLE001
                rows.append(self._skipped(name, e))
        return rows

    def run_vector_stores(self, specs: list[str], n_query_repeats: int = 3) -> list[dict[str, Any]]:
        chunks, rows = self._default_chunks(), []
        emb = get_embedder(self.defaults.get("embedder", "lsa"))
        texts = [f"{c.title}. {c.text}" for c in chunks]
        emb.fit(texts)
        vecs = emb.embed_documents(texts)
        ids = [c.id for c in chunks]
        qv = np.stack([emb.embed_query(q.query) for q in self.qa])
        exact = NumpyStore()
        exact.add(ids, vecs)
        truth = [{i for i, _ in exact.search(v, self.top_k)} for v in qv]
        by_id = {c.id: c for c in chunks}
        for spec in specs:
            try:
                store = get_vector_store(spec)
                t0 = time.perf_counter()
                store.add(ids, vecs)
                t_index = (time.perf_counter() - t0) * 1000
                lat = []
                for _ in range(n_query_repeats):
                    for v in qv:
                        t1 = time.perf_counter()
                        store.search(v, self.top_k)
                        lat.append((time.perf_counter() - t1) * 1000)
                found = [store.search(v, self.top_k) for v in qv]
                overlap = float(np.mean([len({i for i, _ in f} & t) / len(t) for f, t in zip(found, truth)]))
                from scholarrag.schema import ScoredChunk

                lookup = {q.query: f for q, f in zip(self.qa, found)}
                row = self._evaluate(f"store:{spec}", lambda q, lookup=lookup: [ScoredChunk(by_id[i], s) for i, s in lookup[q]],
                                     {"name": spec, "index_ms": t_index, "recall_vs_exact@10": overlap,
                                      "query_p50_ms": float(np.percentile(lat, 50)),
                                      "query_p95_ms": float(np.percentile(lat, 95))})
                rows.append(row)
            except Exception as e:  # noqa: BLE001
                rows.append(self._skipped(spec, e))
        return rows

    def run_rerankers(self, specs: list[str], candidate_k: int = 30) -> list[dict[str, Any]]:
        chunks, rows = self._default_chunks(), []
        hybrid = self._hybrid(chunks)
        cache = {q.query: hybrid.retrieve(q.query, candidate_k) for q in self.qa}
        for spec in specs:
            try:
                rr = get_reranker(spec, idf=hybrid.sparse.idf)
                rows.append(self._evaluate(f"rerank:{spec}",
                                           lambda q, rr=rr: rr.rerank(q, cache[q], self.top_k),
                                           {"name": spec, "candidate_k": candidate_k}))
            except Exception as e:  # noqa: BLE001
                rows.append(self._skipped(spec, e))
        return rows

    def run_router(self, folds: int = 5) -> list[dict[str, Any]]:
        from sklearn.model_selection import StratifiedKFold

        queries, labels = load_router_dataset(self.config["router_data"])
        bm25 = BM25Retriever()
        bm25.index(self._default_chunks())
        router = AdaptiveRouter(bm25)
        feats = [router.features(q) for q in queries]
        x = np.stack([router._vector(f) for f in feats])
        y = np.array(labels)
        classes = ["retrieve", "parametric", "abstain"]
        preds_lr = np.empty_like(y)
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=7)
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        for tr, te in skf.split(x, y):
            sc = StandardScaler().fit(x[tr])
            clf = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced").fit(sc.transform(x[tr]), y[tr])
            preds_lr[te] = clf.predict(sc.transform(x[te]))
        preds_rules = [router.rule_decide(f)[0].value for f in feats]
        always = [RetrievalDecision.RETRIEVE.value] * len(y)
        rows = []
        for name, p in (("always-retrieve", always), ("rule-cascade", preds_rules),
                        (f"learned-logreg ({folds}-fold CV)", list(preds_lr))):
            rep = classification_report(list(y), list(p), classes)
            n_retrieve_calls = sum(1 for v in p if v == "retrieve")
            rows.append({"config": f"router:{name}", "status": "ok", "name": name, "accuracy": rep["accuracy"],
                         "macro_f1": rep["macro_f1"],
                         **{f"f1[{c}]": rep["per_class"][c]["f1"] for c in classes},
                         "retrieval_calls_saved": 1 - n_retrieve_calls / len(y),
                         "confusion_matrix": rep["confusion_matrix"], "labels": classes})
        router.fit(queries, labels)
        self.router_importance = router.feature_importance()
        return rows

    # ------------------------------------------------------------------ driver
    def run(self, only: list[str] | None = None) -> dict[str, Any]:
        exps = self.config.get("experiments", {})
        plan = {
            "chunking": lambda: self.run_chunking(exps["chunking"]),
            "embeddings": lambda: self.run_embeddings(exps["embeddings"]),
            "retrieval": lambda: self.run_retrieval(exps["retrieval"]),
            "vector_stores": lambda: self.run_vector_stores(exps["vector_stores"]),
            "rerankers": lambda: self.run_rerankers(exps["rerankers"], exps.get("rerank_candidates", 30)),
            "router": lambda: self.run_router(exps.get("router_folds", 5)),
        }
        timings = {}
        for name, fn in plan.items():
            if (only and name not in only) or name not in exps and name != "router":
                continue
            if name == "router" and not exps.get("router", True):
                continue
            t0 = time.perf_counter()
            try:
                self.results[name] = fn()
            except Exception:  # noqa: BLE001
                self.results[name] = [{"config": name, "status": "error", "reason": traceback.format_exc()[-400:]}]
            timings[name] = round(time.perf_counter() - t0, 2)
        self.significance = self._significance()
        meta = {"python": platform.python_version(), "platform": platform.platform(), "n_docs": len(self.docs),
                "n_queries": len(self.qa), "top_k": self.top_k, "defaults": self.defaults,
                "experiment_seconds": timings}
        return {"meta": meta, "results": self.results, "significance": self.significance,
                "router_feature_importance": getattr(self, "router_importance", {})}

    def _significance(self) -> list[dict[str, Any]]:
        base = "ret:bm25"
        if base not in self._per_query:
            return []
        out = []
        for label, scores in self._per_query.items():
            if label == base or not (label.startswith("ret:") or label.startswith("rerank:")):
                continue
            out.append({"system": label, "baseline": base,
                        "delta_ndcg@10": float(scores.mean() - self._per_query[base].mean()),
                        "p_value": paired_permutation_test(scores, self._per_query[base])})
        return out

    # ------------------------------------------------------------------ outputs
    def save(self, report: dict[str, Any]) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for exp, rows in report["results"].items():
            keys = sorted({k for r in rows for k in r if k not in ("confusion_matrix", "labels")},
                          key=lambda k: (k != "config", k != "status", k))
            with open(self.out_dir / f"{exp}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
                w.writeheader()
                for r in rows:
                    w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        from scholarrag.evaluation.report import render_figures, render_markdown

        render_figures(report, self.out_dir / "figures")
        (self.out_dir / "REPORT.md").write_text(render_markdown(report), encoding="utf-8")
