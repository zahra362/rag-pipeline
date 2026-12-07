"""Text chunking for the RAG pipeline.

Documents are split into overlapping word windows so that a relevant
passage is not lost at a chunk boundary.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage from a source document."""

    chunk_id: str
    source: str
    text: str
    position: int


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 60,
    overlap: int = 15,
) -> list[Chunk]:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` words.

    Args:
        text: The full document text.
        source: A short name identifying the document, used in citations.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of words shared between consecutive chunks.

    Returns:
        A list of chunks in document order. Empty text yields no chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    for position, start in enumerate(range(0, len(words), step)):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(
            Chunk(
                chunk_id=f"{source}#{position}",
                source=source,
                text=" ".join(window),
                position=position,
            )
        )
        if start + chunk_size >= len(words):
            break
    return chunks
