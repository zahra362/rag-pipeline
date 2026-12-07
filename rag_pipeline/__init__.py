"""A small, dependency-free retrieval-augmented generation (RAG) pipeline."""

from .chunking import Chunk, chunk_text
from .embeddings import TfidfEmbedder, tokenize
from .index import InMemoryVectorIndex, SearchResult, cosine_similarity
from .pipeline import Answer, RagPipeline

__all__ = [
    "Answer",
    "Chunk",
    "InMemoryVectorIndex",
    "RagPipeline",
    "SearchResult",
    "TfidfEmbedder",
    "chunk_text",
    "cosine_similarity",
    "tokenize",
]
