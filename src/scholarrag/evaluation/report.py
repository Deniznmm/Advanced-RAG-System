"""Render benchmark results into figures (PNG) and a Markdown report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# Validated categorical slots (light surface) + text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def _style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT, "text.color": TEXT,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    })


def _ok(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("status") == "ok"]


def _hbar(ax, labels, values, color=BLUE, fmt="{:.3f}", xlabel="nDCG@10"):
    y = np.arange(len(labels))
    ax.barh(y, values, height=0.55, color=color)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    vmax = max(values) if len(values) else 1
    for yi, v in zip(y, values):
        ax.text(v + vmax * 0.01, yi, fmt.format(v), va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, vmax * 1.15)


def render_figures(report: dict[str, Any], out: Path) -> list[Path]:
    _style()
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    res, paths = report["results"], []

    def save(fig, name):
        p = out / name
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)

    if rows := _ok(res.get("retrieval", [])):
        # Dot plot (not bars) so a zoomed axis is honest: position, not length, encodes the value.
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.6))
        y = np.arange(len(rows))
        lex = np.array([r.get("ndcg@10[lexical]", 0) for r in rows])
        par = np.array([r.get("ndcg@10[paraphrase]", 0) for r in rows])
        ax.hlines(y, np.minimum(lex, par), np.maximum(lex, par), color=GRID, lw=2, zorder=1)
        ax.scatter(lex, y, s=64, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3, label="lexical queries")
        ax.scatter(par, y, s=64, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=3,
                   label="paraphrased queries")
        for yi, b in zip(y, par):
            ax.text(b - 0.003, yi + 0.32, f"{b:.3f}", ha="center", fontsize=8, color=TEXT2)
        ax.set_yticks(y, [r["name"] for r in rows])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        lo = float(min(lex.min(), par.min()))
        ax.set_xlim(max(0.0, lo - 0.03), 1.005)
        ax.set_xlabel("nDCG@10 (axis zoomed)")
        ax.set_title("Retrieval mode: lexical vs. paraphrased queries", pad=28)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9, handletextpad=0.3)
        save(fig, "retrieval_modes.png")

    for key, title, fname, metric in (
            ("chunking", "Chunking strategy: passage-level MRR (hybrid RRF)", "chunking.png", "passage_mrr@10"),
            ("embeddings", "Embedding model (dense retrieval)", "embeddings.png", "ndcg@10"),
            ("rerankers", "Second-stage reranker (on hybrid top-30)", "rerankers.png", "passage_mrr@10")):
        if rows := _ok(res.get(key, [])):
            fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.3))
            labels = [r["name"] + (f"  ({r['n_chunks']} chunks)" if "n_chunks" in r else "") for r in rows]
            _hbar(ax, labels, [r[metric] for r in rows], xlabel=metric)
            ax.set_title(title)
            save(fig, fname)

    if rows := _ok(res.get("vector_stores", [])):
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.3))
        _hbar(ax, [r["name"] for r in rows], [r["query_p50_ms"] for r in rows], color=AQUA, fmt="{:.2f} ms",
              xlabel="median query latency (ms, lower is better)")
        ax.set_title("Vector store query latency (top-10)")
        save(fig, "vector_stores.png")

    if rows := [r for r in _ok(res.get("router", [])) if "learned" in r["name"]]:
        r = rows[0]
        cm = np.array(r["confusion_matrix"])
        norm = cm / cm.sum(axis=1, keepdims=True)
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(3), r["labels"])
        ax.set_yticks(range(3), r["labels"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=9,
                        color=SURFACE if norm[i, j] > 0.55 else TEXT)
        ax.set_title("Adaptive router (5-fold CV)")
        save(fig, "router_confusion.png")

    alpha_rows = sorted([r for r in _ok(res.get("retrieval", [])) if "alpha" in r["name"]],
                        key=lambda r: float(r["name"].split("=")[-1]))
    if len(alpha_rows) >= 3:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        xs = [float(r["name"].split("=")[-1]) for r in alpha_rows]
        ax.plot(xs, [r["ndcg@10"] for r in alpha_rows], color=BLUE, lw=2, marker="o", ms=7, label="all queries")
        ax.plot(xs, [r["ndcg@10[paraphrase]"] for r in alpha_rows], color=ORANGE, lw=2, marker="o", ms=7,
                label="paraphrased")
        ax.set_xlabel("alpha (0 = pure BM25, 1 = pure dense)")
        ax.set_ylabel("nDCG@10")
        ax.set_title("Convex fusion weight sweep")
        ax.legend()
        save(fig, "alpha_sweep.png")
    return paths


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    body = []
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        body.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(body)


def render_markdown(report: dict[str, Any]) -> str:
    res, meta = report["results"], report["meta"]
    lines = ["# Benchmark report", "",
             f"Corpus: **{meta['n_docs']} papers**, **{meta['n_queries']} labelled queries**, top-k = {meta['top_k']}. "
             f"Python {meta['python']}.", ""]
    sections = {
        "chunking": ["name", "n_chunks", "avg_words", "ndcg@10", "passage_mrr@10", "evidence@1", "evidence@3"],
        "embeddings": ["name", "dim", "ndcg@10", "passage_mrr@10", "recall@5", "ndcg@10[paraphrase]", "latency_p50_ms"],
        "retrieval": ["name", "ndcg@10", "passage_mrr@10", "evidence@1", "recall@5", "ndcg@10[lexical]", "ndcg@10[paraphrase]",
                      "latency_p50_ms"],
        "vector_stores": ["name", "index_ms", "query_p50_ms", "query_p95_ms", "recall_vs_exact@10", "ndcg@10"],
        "rerankers": ["name", "ndcg@10", "passage_mrr@10", "evidence@1", "recall@5", "latency_p50_ms"],
        "router": ["name", "accuracy", "macro_f1", "f1[retrieve]", "f1[parametric]", "f1[abstain]",
                   "retrieval_calls_saved"],
    }
    for exp, cols in sections.items():
        if exp not in res:
            continue
        lines += [f"## {exp.replace('_', ' ').title()}", "", _table(_ok(res[exp]), cols), ""]
        skipped = [r for r in res[exp] if r.get("status") != "ok"]
        if skipped:
            lines += ["Skipped (model not available in this environment):", ""]
            lines += [f"- `{r['config']}` — {r.get('reason', '')}" for r in skipped]
            lines.append("")
    if report.get("significance"):
        lines += ["## Significance vs. BM25 (paired permutation test, nDCG@10)", "",
                  _table(report["significance"], ["system", "delta_ndcg@10", "p_value"]), ""]
    return "\n".join(lines)
