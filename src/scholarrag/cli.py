"""Command-line interface: ``scholarrag --help``."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(add_completion=False, help="ScholarRAG — advanced RAG for scientific literature.",
                  rich_markup_mode="rich")
console = Console()

DEFAULT_CORPUS = "data/corpus/papers.jsonl"


def _build(config: str | None, corpus: str):
    from scholarrag import ScholarRAG, ScholarRAGConfig
    from scholarrag.ingestion import load_directory, load_jsonl

    cfg = ScholarRAGConfig.from_yaml(config) if config else ScholarRAGConfig()
    p = Path(corpus)
    docs = load_jsonl(p) if p.suffix == ".jsonl" else load_directory(p)
    with console.status(f"Indexing {len(docs)} documents…"):
        return ScholarRAG(cfg).index(docs)


@app.command()
def ask(question: str, config: str = typer.Option(None, "--config", "-c"),
        corpus: str = typer.Option(DEFAULT_CORPUS, "--corpus"), show_context: bool = False,
        as_json: bool = typer.Option(False, "--json")) -> None:
    """Answer a question with adaptive retrieval and citations."""
    rag = _build(config, corpus)
    ans = rag.answer(question)
    if as_json:
        console.print_json(json.dumps(ans.to_dict()))
        return
    color = {"retrieve": "green", "parametric": "cyan", "abstain": "yellow"}[ans.decision.value]
    console.print(Panel(ans.answer, title=f"[{color}]{ans.decision.value.upper()}[/] · confidence "
                                          f"{ans.confidence:.2f}", border_style=color))
    for i, c in enumerate(ans.contexts, 1):
        mark = "★" if c.chunk.id in ans.citations else " "
        console.print(f" {mark} [{i}] [bold]{c.chunk.title}[/] [dim]({c.chunk.id}, score {c.score:.3f})[/]")
        if show_context:
            console.print(f"     [dim]{c.chunk.text[:300]}…[/]")
    console.print(f"[dim]timings (ms): {', '.join(f'{k}={v:.1f}' for k, v in ans.timings_ms.items())}[/]")


@app.command()
def search(query: str, k: int = 5, config: str = typer.Option(None, "--config", "-c"),
           corpus: str = typer.Option(DEFAULT_CORPUS, "--corpus")) -> None:
    """Paper-level semantic + keyword search."""
    from scholarrag.research import PaperAssistant

    rows = PaperAssistant(_build(config, corpus)).search_papers(query, k=k)
    t = Table(title=f"Top papers for: {query}")
    for col in ("#", "Paper", "Year", "Score", "Chunks"):
        t.add_column(col)
    for i, r in enumerate(rows, 1):
        t.add_row(str(i), r["title"], str(r["year"]), f"{r['score']:.3f}", str(r["matched_chunks"]))
    console.print(t)


@app.command()
def extract(doc_id: str, config: str = typer.Option(None, "--config", "-c"),
            corpus: str = typer.Option(DEFAULT_CORPUS, "--corpus")) -> None:
    """Extract task, methods, datasets, metrics, results and limitations from a paper."""
    from scholarrag.research import PaperAssistant

    ins = PaperAssistant(_build(config, corpus)).extract(doc_id)
    console.print_json(ins.model_dump_json())


@app.command()
def compare(doc_ids: list[str] = typer.Argument(None), query: str = typer.Option(None, "--query", "-q"),
            k: int = 4, config: str = typer.Option(None, "--config", "-c"),
            corpus: str = typer.Option(DEFAULT_CORPUS, "--corpus")) -> None:
    """Compare papers (by id, or the top-k papers for a query) in a side-by-side table."""
    from scholarrag.research import PaperAssistant

    out = PaperAssistant(_build(config, corpus)).compare(doc_ids or None, query=query, k=k)
    console.print(Markdown(out["table_markdown"]))
    console.print(Panel(out["summary"], title="Synthesis"))


@app.command()
def benchmark(config: str = "configs/benchmark.yaml", only: list[str] = typer.Option(None, "--only"),
              out: str = typer.Option(None, "--out")) -> None:
    """Run the component benchmark and write CSV/JSON/figures/REPORT.md."""
    from scholarrag.evaluation.benchmark import Benchmark

    b = Benchmark.from_yaml(config, out)
    with console.status("Benchmarking…"):
        rep = b.run(only)
    b.save(rep)
    console.print(Markdown((b.out_dir / "REPORT.md").read_text(encoding="utf-8")))


@app.command("arxiv")
def arxiv_ingest(query: str, max_results: int = 25, out: str = "data/corpus/arxiv.jsonl") -> None:
    """Fetch abstracts from arXiv into a JSONL corpus."""
    from scholarrag.ingestion import search_arxiv

    docs = search_arxiv(query, max_results)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"id": d.id, "text": d.text, "metadata": d.metadata}, ensure_ascii=False) + "\n" for d in docs)
    console.print(f"[green]Saved {len(docs)} papers to {out}[/]")


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Start the REST API (FastAPI + Uvicorn)."""
    import uvicorn

    uvicorn.run("scholarrag.api.server:app", host=host, port=port)


if __name__ == "__main__":
    app()
