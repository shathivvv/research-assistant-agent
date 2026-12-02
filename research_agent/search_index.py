"""
A tiny, dependency-free BM25 search index.

Both tools (web search and document retrieval) need to rank text against a
query. Rather than pull in a vector DB or scikit-learn, we implement BM25,
the classic ranking function used by search engines like Lucene/Elastic.
It's ~40 lines, deterministic, and fast for a corpus of this size.

Trade-off: BM25 matches *words*, not *meaning*. "car" won't match
"automobile". Swapping in embeddings is listed as a future improvement.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

# Common words that carry no meaning for ranking.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "this", "to", "what", "when", "which", "who", "why", "with", "vs", "versus",
    "about", "tell", "me", "explain", "between", "compare",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords and 1-char tokens."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in STOPWORDS]


@dataclass
class Document:
    title: str
    url: str
    content: str
    tokens: list[str] = field(default_factory=list)


class BM25Index:
    """Rank documents for a query with the BM25 formula."""

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        for d in docs:
            # Title words count double: a match in the title is a strong signal.
            d.tokens = tokenize(d.title) * 2 + tokenize(d.content)
        self.avg_len = sum(len(d.tokens) for d in docs) / max(len(docs), 1)
        # Document frequency: in how many docs does each term appear?
        df = Counter(term for d in docs for term in set(d.tokens))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3, min_score: float = 0.5) -> list[tuple[Document, float]]:
        """Return up to `k` (document, score) pairs, best first.

        Results scoring below `min_score` are dropped, so an off-topic query
        returns an empty list instead of weak, misleading matches.
        """
        q_terms = tokenize(query)
        scored = []
        for d in self.docs:
            tf = Counter(d.tokens)
            score = 0.0
            for t in q_terms:
                if t not in tf:
                    continue
                f = tf[t]
                norm = 1 - self.b + self.b * len(d.tokens) / self.avg_len
                score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * norm)
            if score >= min_score:
                scored.append((d, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
