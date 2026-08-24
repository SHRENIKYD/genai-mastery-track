"""Module 1.1 — Tokenization & the Byte-Pair Frontier

GenAI Mastery Track · Phase 1
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-1-*.html.
"""

# A complete, working byte-level BPE. Training and encoding, no dependencies.
from collections import Counter

def get_pair_counts(ids_list: list[list[int]]) -> Counter:
    counts = Counter()
    for ids in ids_list:
        counts.update(zip(ids, ids[1:]))          # every adjacent pair
    return counts

def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return out

def train_bpe(words: list[str], vocab_size: int) -> dict[tuple[int, int], int]:
    """words: pre-tokenized chunks. Merges never cross chunk boundaries."""
    assert vocab_size > 256, "vocab must exceed the 256 base bytes"
    corpus = [list(w.encode("utf-8")) for w in words]
    merges: dict[tuple[int, int], int] = {}
    for new_id in range(256, vocab_size):
        counts = get_pair_counts(corpus)
        if not counts:
            break
        best = max(counts, key=counts.get)
        if counts[best] < 2:                       # nothing left worth fusing
            break
        corpus = [merge(ids, best, new_id) for ids in corpus]
        merges[best] = new_id
    return merges

def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        pairs = set(zip(ids, ids[1:]))
        # apply the EARLIEST-learned applicable merge — order is the algorithm
        candidate = min(pairs, key=lambda p: merges.get(p, float("inf")))
        if candidate not in merges:
            break
        ids = merge(ids, candidate, merges[candidate])
    return ids
