"""Document loaders: JSONL corpora, PDFs (layout-aware Markdown via PyMuPDF4LLM) and the arXiv API."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from scholarrag.schema import Document

SECTION_ORDER = ("abstract", "introduction", "method", "experiments", "results", "limitations", "conclusion")


def record_to_document(rec: dict[str, Any]) -> Document:
    """Accepts either ``{"id","text","metadata"}`` or a paper record with a ``sections`` dict."""
    if "text" in rec and "sections" not in rec:
        return Document(str(rec["id"]), rec["text"], dict(rec.get("metadata", {})))
    sections: dict[str, str] = rec.get("sections", {})
    ordered = [k for k in SECTION_ORDER if k in sections] + [k for k in sections if k not in SECTION_ORDER]
    body = "\n\n".join(f"## {k.capitalize()}\n{sections[k].strip()}" for k in ordered)
    meta = {k: rec[k] for k in ("title", "authors", "year", "venue", "arxiv_id", "url") if k in rec}
    return Document(str(rec["id"]), f"# {rec.get('title', rec['id'])}\n\n{body}", meta)


def load_jsonl(path: str | Path) -> list[Document]:
    docs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            docs.append(record_to_document(json.loads(line)))
    return docs


def load_pdf(path: str | Path, doc_id: str | None = None) -> Document:
    """Parse a PDF into Markdown (keeps headings, tables and reading order when pymupdf4llm is present)."""
    path = Path(path)
    try:
        import pymupdf4llm

        text = pymupdf4llm.to_markdown(str(path), show_progress=False)
    except ImportError:
        import pymupdf

        with pymupdf.open(path) as pdf:
            text = "\n\n".join(page.get_text() for page in pdf)
    text = re.sub(r"\n{3,}", "\n\n", text)
    title_match = re.search(r"^#+\s*(.+)$", text, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else path.stem
    return Document(doc_id or path.stem, text, {"title": title, "source": str(path)})


def load_directory(directory: str | Path) -> list[Document]:
    docs: list[Document] = []
    for p in sorted(Path(directory).rglob("*")):
        if p.suffix.lower() == ".pdf":
            docs.append(load_pdf(p))
        elif p.suffix.lower() == ".jsonl":
            docs.extend(load_jsonl(p))
        elif p.suffix.lower() in (".md", ".txt"):
            docs.append(Document(p.stem, p.read_text(encoding="utf-8"), {"title": p.stem}))
    return docs


_ATOM = {"a": "http://www.w3.org/2005/Atom"}


def search_arxiv(query: str, max_results: int = 20, sort_by: str = "relevance") -> list[Document]:
    """Fetch paper metadata + abstracts from the public arXiv API (no key required)."""
    import httpx

    r = httpx.get("https://export.arxiv.org/api/query",
                  params={"search_query": f"all:{query}", "max_results": max_results, "sortBy": sort_by},
                  timeout=30, follow_redirects=True)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    docs = []
    for entry in root.findall("a:entry", _ATOM):
        arxiv_url = entry.findtext("a:id", default="", namespaces=_ATOM)
        arxiv_id = arxiv_url.rsplit("/", 1)[-1]
        title = re.sub(r"\s+", " ", entry.findtext("a:title", default="", namespaces=_ATOM)).strip()
        summary = re.sub(r"\s+", " ", entry.findtext("a:summary", default="", namespaces=_ATOM)).strip()
        authors = [a.findtext("a:name", default="", namespaces=_ATOM) for a in entry.findall("a:author", _ATOM)]
        year = entry.findtext("a:published", default="", namespaces=_ATOM)[:4]
        docs.append(Document(f"arxiv:{arxiv_id}", f"# {title}\n\n## Abstract\n{summary}",
                             {"title": title, "authors": authors, "year": int(year) if year.isdigit() else None,
                              "url": arxiv_url, "arxiv_id": arxiv_id}))
    return docs


__all__ = ["load_directory", "load_jsonl", "load_pdf", "record_to_document", "search_arxiv"]
