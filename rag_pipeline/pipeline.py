"""The end-to-end RAG pipeline: chunk -> embed -> index -> retrieve -> answer.

Answering is extractive by default: the most relevant sentences from the
retrieved chunks are returned with citations, so every claim can be traced
back to a source passage. No external LLM or API key is required.

To generate fluent answers instead, pass ``llm``: any callable that takes
``(question, contexts)`` and returns a string. The pipeline still handles
retrieval and attaches the citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from .chunking import Chunk, chunk_text
from .embeddings import TfidfEmbedder, tokenize
from .index import InMemoryVectorIndex, SearchResult

LlmHook = Callable[[str, list[str]], str]

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    results: list[SearchResult] = field(default_factory=list)


class RagPipeline:
    def __init__(
        self,
        chunk_size: int = 60,
        overlap: int = 15,
        top_k: int = 3,
        min_score: float = 0.05,
        llm: Optional[LlmHook] = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.min_score = min_score
        self.llm = llm
        self.embedder = TfidfEmbedder()
        self.index = InMemoryVectorIndex()
        self._chunks: list[Chunk] = []

    def add_documents(self, documents: dict[str, str]) -> int:
        """Index ``{source_name: text}`` documents. Returns the chunk count."""
        new_chunks: list[Chunk] = []
        for source, text in documents.items():
            new_chunks.extend(
                chunk_text(text, source, self.chunk_size, self.overlap)
            )
        self._chunks.extend(new_chunks)
        # Refit on the full corpus so IDF weights stay consistent.
        vectors = self.embedder.fit_transform([c.text for c in self._chunks])
        self.index = InMemoryVectorIndex()
        self.index.add(self._chunks, vectors)
        return len(new_chunks)

    def retrieve(self, question: str) -> list[SearchResult]:
        query_vector = self.embedder.embed(question)
        results = self.index.search(query_vector, top_k=self.top_k)
        return [r for r in results if r.score >= self.min_score]

    def query(self, question: str) -> Answer:
        results = self.retrieve(question)
        if not results:
            return Answer(
                text="I don't have enough information in the indexed "
                "documents to answer that.",
                citations=[],
                results=[],
            )

        citations = [r.chunk.chunk_id for r in results]
        if self.llm is not None:
            text = self.llm(question, [r.chunk.text for r in results])
        else:
            text = self._extractive_answer(question, results)
        return Answer(text=text, citations=citations, results=results)

    @staticmethod
    def _extractive_answer(question: str, results: list[SearchResult]) -> str:
        """Pick the sentences that overlap most with the question."""
        query_terms = set(tokenize(question))
        scored: list[tuple[float, str, str]] = []
        for result in results:
            sentences = _SENTENCE_RE.findall(result.chunk.text) or [
                result.chunk.text
            ]
            for sentence in sentences:
                sentence = sentence.strip()
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap:
                    scored.append(
                        (overlap + result.score, sentence, result.chunk.chunk_id)
                    )
        if not scored:
            top = results[0]
            return f"{top.chunk.text} [{top.chunk.chunk_id}]"

        scored.sort(key=lambda item: item[0], reverse=True)
        picked: list[str] = []
        seen: set[str] = set()
        for _, sentence, chunk_id in scored:
            if sentence not in seen:
                seen.add(sentence)
                picked.append(f"{sentence} [{chunk_id}]")
            if len(picked) == 3:
                break
        return " ".join(picked)
