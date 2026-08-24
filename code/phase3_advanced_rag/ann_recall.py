"""Module 3.3 — Vector Stores & ANN Indexes

GenAI Mastery Track · Phase 3
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-3-*.html.
"""

import numpy as np

def recall_at_k(index_search, corpus: np.ndarray, queries: np.ndarray, k=10, **kw):
    """Ground truth by brute force. Run this on every index config change."""
    hits = 0
    for q in queries:
        exact = set(np.argsort(corpus @ q)[::-1][:k].tolist())     # unit-normalized
        approx = set(index_search(q, k=k, **kw))
        hits += len(exact & approx)
    return hits / (k * len(queries))

def sweep_ef(index_search, corpus, queries, k=10, efs=(16, 32, 64, 128, 256, 512)):
    """Find the knee. Recall usually saturates long before latency does."""
    return {ef: round(recall_at_k(index_search, corpus, queries, k, ef_search=ef), 4)
            for ef in efs}

def filtered_recall(index_search, corpus, queries, mask_fn, k=10, **kw):
    """The measurement almost nobody takes: recall UNDER a selective filter."""
    hits = 0
    for q in queries:
        allowed = np.where(mask_fn(q))[0]
        scores = corpus[allowed] @ q
        exact = set(allowed[np.argsort(scores)[::-1][:k]].tolist())
        hits += len(exact & set(index_search(q, k=k, filter=mask_fn(q), **kw)))
    return hits / (k * len(queries))
