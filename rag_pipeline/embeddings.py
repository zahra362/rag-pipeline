"""TF-IDF embeddings implemented with the standard library only.

TF-IDF is a sparse, lexical embedding: terms that appear in few
documents get a higher weight than terms that appear everywhere.
It needs no model download and no API key, which makes it a good
baseline before reaching for dense neural embeddings.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how in is it of on or "
    "that the to what when where which who why with".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, minus a small stopword list."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class TfidfEmbedder:
    """Fit a vocabulary + IDF weights on a corpus, then embed texts."""

    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        document_frequency: Counter[str] = Counter()
        for text in texts:
            document_frequency.update(set(tokenize(text)))

        terms = sorted(document_frequency)
        self.vocabulary = {term: i for i, term in enumerate(terms)}
        n_docs = max(len(texts), 1)
        # Smoothed IDF, always >= 1 so common terms still contribute a little.
        self.idf = [
            math.log((1 + n_docs) / (1 + document_frequency[term])) + 1.0
            for term in terms
        ]
        return self

    def embed(self, text: str) -> list[float]:
        """Return the L2-normalized TF-IDF vector for ``text``."""
        vector = [0.0] * len(self.vocabulary)
        counts = Counter(tokenize(text))
        for term, count in counts.items():
            index = self.vocabulary.get(term)
            if index is not None:
                # Sublinear term frequency dampens repeated words.
                vector[index] = (1.0 + math.log(count)) * self.idf[index]
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector

    def fit_transform(self, texts: list[str]) -> list[list[float]]:
        self.fit(texts)
        return [self.embed(text) for text in texts]
