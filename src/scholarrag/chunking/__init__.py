"""Chunking strategies.

All chunkers implement ``split(document) -> list[Chunk]``. They are registered under
short names so that configs and the benchmark can refer to them declaratively:

=================  ==========================================================
``fixed``          Fixed-size word windows with overlap (classic baseline)
``recursive``      Recursive character splitter (paragraph -> line -> sentence -> word)
``sentence``       Sentence windows (N sentences, stride S)
``semantic``       Embedding-based breakpoints between consecutive sentences
``section``        Respect markdown / paper section headers, then recurse
=================  ==========================================================
"""

from scholarrag.chunking.chunkers import (
    BaseChunker,
    FixedSizeChunker,
    RecursiveChunker,
    SectionChunker,
    SemanticChunker,
    SentenceWindowChunker,
    get_chunker,
)

__all__ = [
    "BaseChunker",
    "FixedSizeChunker",
    "RecursiveChunker",
    "SectionChunker",
    "SemanticChunker",
    "SentenceWindowChunker",
    "get_chunker",
]
