"""Module 2.2 — Few-Shot & In-Context Learning

GenAI Mastery Track · Phase 2
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-2-*.html.
"""

import numpy as np
from collections import defaultdict

def select_examples(query_vec, bank_vecs, bank, k=4, balance_key="label"):
    """kNN retrieval + label balancing + recency-aware ordering."""
    sims = bank_vecs @ query_vec                       # both unit-normalized (1.2)
    order = np.argsort(sims)[::-1]

    # Round-robin across labels so no single label dominates the prompt.
    by_label, chosen = defaultdict(list), []
    for i in order:
        by_label[bank[i][balance_key]].append(i)
    labels = sorted(by_label, key=lambda L: -sims[by_label[L][0]])
    while len(chosen) < k and any(by_label.values()):
        for L in labels:
            if by_label[L] and len(chosen) < k:
                chosen.append(by_label[L].pop(0))

    # Ascending similarity: the CLOSEST example ends up last, next to the query.
    return [bank[i] for i in sorted(chosen, key=lambda i: sims[i])]
