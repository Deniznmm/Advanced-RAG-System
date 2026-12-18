from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from scholarrag.schema import Chunk, Document
from scholarrag.text import split_sentences

if TYPE_CHECKING:  # pragma: no cover
    from scholarrag.embeddings.base import Embedder


class BaseChunker(ABC):
    name: str = "base"

    @abstractmethod
    def _split_text(self, text: str) -> list[str]:
        ...

    def split(self, document: Document) -> list[Chunk]:
        pieces = [p.strip() for p in self._split_text(document.text) if p.strip()]
        chunks: list[Chunk] = []
        cursor = 0
        for i, piece in enumerate(pieces):
            start = document.text.find(piece[:40], cursor)
            start = start if start >= 0 else cursor
            meta = {k: v for k, v in document.metadata.items() if k in ("title", "year", "venue", "authors")}
            meta.update({"chunk_index": i, "n_chunks": len(pieces), "chunker": self.name})
            chunks.append(
                Chunk(
                    id=f"{document.id}::c{i}",
                    doc_id=document.id,
                    text=piece,
                    metadata=meta,
                    start=start,
                    end=start + len(piece),
                )
            )
            cursor = start + 1
        return chunks

    def split_many(self, documents: list[Document]) -> list[Chunk]:
        out: list[Chunk] = []
        for d in documents:
            out.extend(self.split(d))
        return out

    def describe(self) -> str:
        return self.name


class FixedSizeChunker(BaseChunker):
    """Fixed windows of ``chunk_size`` words with ``overlap`` words of overlap."""

    name = "fixed"

    def __init__(self, chunk_size: int = 200, overlap: int = 40):
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size, self.overlap = chunk_size, overlap

    def _split_text(self, text: str) -> list[str]:
        words = text.split()
        step = self.chunk_size - self.overlap
        out = []
        for i in range(0, max(len(words), 1), step):
            window = words[i : i + self.chunk_size]
            if window:
                out.append(" ".join(window))
            if i + self.chunk_size >= len(words):
                break
        return out

    def describe(self) -> str:
        return f"fixed-{self.chunk_size}w/o{self.overlap}"


class RecursiveChunker(BaseChunker):
    """Recursively split on progressively finer separators until pieces fit ``chunk_size`` chars."""

    name = "recursive"
    separators = ("\n## ", "\n\n", "\n", ". ", "; ", ", ", " ")

    def __init__(self, chunk_size: int = 1000, overlap: int = 150):
        self.chunk_size, self.overlap = chunk_size, overlap

    def _recurse(self, text: str, seps: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size or not seps:
            return [text]
        sep, rest = seps[0], seps[1:]
        parts = text.split(sep)
        if len(parts) == 1:
            return self._recurse(text, rest)
        pieces, buf = [], ""
        for part in parts:
            candidate = f"{buf}{sep}{part}" if buf else part
            if len(candidate) <= self.chunk_size:
                buf = candidate
            else:
                if buf:
                    pieces.append(buf)
                if len(part) > self.chunk_size:
                    pieces.extend(self._recurse(part, rest))
                    buf = ""
                else:
                    buf = part
        if buf:
            pieces.append(buf)
        return pieces

    def _split_text(self, text: str) -> list[str]:
        pieces = self._recurse(text, self.separators)
        if self.overlap <= 0 or len(pieces) < 2:
            return pieces
        out = [pieces[0]]
        for prev, cur in zip(pieces, pieces[1:]):
            tail = prev[-self.overlap :]
            cut = tail.find(" ")
            tail = tail[cut + 1 :] if cut >= 0 else tail
            out.append(f"{tail} {cur}".strip())
        return out

    def describe(self) -> str:
        return f"recursive-{self.chunk_size}c"


class SentenceWindowChunker(BaseChunker):
    """Groups of ``window`` sentences, sliding by ``stride`` sentences."""

    name = "sentence"

    def __init__(self, window: int = 5, stride: int = 4):
        self.window, self.stride = window, max(1, stride)

    def _split_text(self, text: str) -> list[str]:
        sents = split_sentences(text)
        out = []
        for i in range(0, max(len(sents), 1), self.stride):
            group = sents[i : i + self.window]
            if group:
                out.append(" ".join(group))
            if i + self.window >= len(sents):
                break
        return out

    def describe(self) -> str:
        return f"sentence-{self.window}/{self.stride}"


class SemanticChunker(BaseChunker):
    """Split where the embedding distance between adjacent sentences spikes.

    Breakpoints are placed at distances above the ``breakpoint_percentile`` of the
    document's distance distribution (the approach popularised by Greg Kamradt and
    later adopted by LangChain / LlamaIndex), with min/max size guards.
    """

    name = "semantic"

    def __init__(self, embedder: Embedder, breakpoint_percentile: float = 80.0,
                 min_sentences: int = 2, max_words: int = 300, buffer: int = 1):
        self.embedder = embedder
        self.pct, self.min_sentences, self.max_words, self.buffer = (
            breakpoint_percentile, min_sentences, max_words, buffer)

    def _split_text(self, text: str) -> list[str]:
        sents = split_sentences(text)
        if len(sents) <= self.min_sentences:
            return [" ".join(sents)] if sents else []
        # Each sentence is embedded together with its neighbours to smooth noise.
        windows = [" ".join(sents[max(0, i - self.buffer) : i + self.buffer + 1]) for i in range(len(sents))]
        emb = self.embedder.embed_documents(windows)
        sims = np.sum(emb[:-1] * emb[1:], axis=1)
        dists = 1.0 - sims
        threshold = float(np.percentile(dists, self.pct))
        out, cur = [], [sents[0]]
        for i, d in enumerate(dists, start=1):
            too_long = sum(len(s.split()) for s in cur) + len(sents[i].split()) > self.max_words
            if (d > threshold and len(cur) >= self.min_sentences) or too_long:
                out.append(" ".join(cur))
                cur = []
            cur.append(sents[i])
        if cur:
            out.append(" ".join(cur))
        return out

    def describe(self) -> str:
        return f"semantic-p{int(self.pct)}"


class SectionChunker(BaseChunker):
    """Structure-aware: split on section headers first ("## Method", "Limitations:"), then recurse."""

    name = "section"
    _header = re.compile(r"\n(?=(?:#{1,4} |[A-Z][A-Za-z ]{2,40}:\s))")

    def __init__(self, chunk_size: int = 1000, overlap: int = 100, min_words: int = 60):
        self.inner = RecursiveChunker(chunk_size, overlap)
        self.min_words = min_words

    def _split_text(self, text: str) -> list[str]:
        sections = [s.strip() for s in self._header.split("\n" + text) if s.strip()]
        # Merge tiny sections (titles, one-line headers) forward so no chunk is a bare heading.
        merged: list[str] = []
        buf = ""
        for sec in sections:
            buf = f"{buf}\n\n{sec}" if buf else sec
            if len(buf.split()) >= self.min_words and len(buf) <= self.inner.chunk_size or len(buf) > self.inner.chunk_size:
                merged.append(buf)
                buf = ""
        if buf:
            if merged and len(buf.split()) < self.min_words and len(merged[-1]) + len(buf) <= self.inner.chunk_size:
                merged[-1] = f"{merged[-1]}\n\n{buf}"
            else:
                merged.append(buf)
        out: list[str] = []
        for sec in merged:
            out.extend(self.inner._split_text(sec))
        return out

    def describe(self) -> str:
        return f"section-{self.inner.chunk_size}c"


def get_chunker(name: str, embedder: Embedder | None = None, **kwargs: Any) -> BaseChunker:
    name = name.lower()
    if name == "fixed":
        return FixedSizeChunker(**kwargs)
    if name == "recursive":
        return RecursiveChunker(**kwargs)
    if name == "sentence":
        return SentenceWindowChunker(**kwargs)
    if name == "section":
        return SectionChunker(**kwargs)
    if name == "semantic":
        if embedder is None:
            raise ValueError("The semantic chunker needs an embedder")
        return SemanticChunker(embedder, **kwargs)
    raise KeyError(f"Unknown chunker '{name}'")
