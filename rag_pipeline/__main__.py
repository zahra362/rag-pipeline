"""Command-line demo: index the sample documents and ask questions.

Usage:
    python -m rag_pipeline "What is provider fairness?"
    python -m rag_pipeline            # runs a few built-in demo questions
"""

from __future__ import annotations

import sys
from pathlib import Path

from .pipeline import RagPipeline

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"

DEMO_QUESTIONS = [
    "What does fairness mean for providers in a recommender system?",
    "Why is cold start hard for new users?",
    "How can exposure be measured over time?",
    "What is the capital of France?",
]


def load_sample_documents() -> dict[str, str]:
    documents = {}
    for path in sorted(SAMPLE_DIR.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        # Drop Markdown headings so extractive answers read as prose.
        documents[path.stem] = "\n".join(
            line for line in lines if not line.lstrip().startswith("#")
        )
    return documents


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    pipeline = RagPipeline()
    count = pipeline.add_documents(load_sample_documents())
    print(f"Indexed {count} chunks from {len(load_sample_documents())} documents.\n")

    questions = [" ".join(argv)] if argv else DEMO_QUESTIONS
    for question in questions:
        answer = pipeline.query(question)
        print(f"Q: {question}")
        print(f"A: {answer.text}")
        if answer.citations:
            print(f"   Sources: {', '.join(answer.citations)}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
