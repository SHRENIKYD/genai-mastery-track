"""Module 3.4 — Hybrid Search & Query Transformation

GenAI Mastery Track · Phase 3
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-3-*.html.
"""

from collections import defaultdict
import math, re

def rrf(ranked_lists: list[list[str]], k: int = 60, weights=None) -> list[tuple[str, float]]:
    """Fuse any number of ranked ID lists. Scores are never compared."""
    weights = weights or [1.0] * len(ranked_lists)
    scores = defaultdict(float)
    for w, lst in zip(weights, ranked_lists):
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class BM25:
    def __init__(self, docs: list[list[str]], k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.N, 1)
        self.df = defaultdict(int)
        for d in docs:
            for t in set(d):
                self.df[t] += 1

    def idf(self, t: str) -> float:
        n = self.df.get(t, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def search(self, query: list[str], k=50) -> list[int]:
        out = []
        for i, d in enumerate(self.docs):
            dl, s = len(d), 0.0
            for t in query:
                f = d.count(t)
                if f:
                    s += self.idf(t) * f * (self.k1 + 1) / (
                         f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s: out.append((i, s))
        return [i for i, _ in sorted(out, key=lambda x: -x[1])[:k]]
