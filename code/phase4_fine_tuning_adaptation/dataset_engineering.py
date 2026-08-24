"""Module 4.2 — Dataset Engineering

GenAI Mastery Track · Phase 4
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-4-*.html.
"""

import hashlib, re
from collections import Counter

def shingles(text: str, n: int = 5) -> set[int]:
    w = re.findall(r"\w+", text.lower())
    return {hash(tuple(w[i:i+n])) for i in range(max(len(w) - n + 1, 0))}

def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 0.0

def dedupe(examples: list[dict], threshold: float = 0.8) -> list[dict]:
    """Exact hash first (cheap), then near-duplicate by shingle overlap."""
    seen_exact, kept, kept_sh = set(), [], []
    for ex in examples:
        h = hashlib.sha256((ex["input"] + ex["output"]).encode()).hexdigest()
        if h in seen_exact:
            continue
        sh = shingles(ex["input"])
        if any(jaccard(sh, k) > threshold for k in kept_sh):
            continue
        seen_exact.add(h); kept.append(ex); kept_sh.append(sh)
    return kept

def decontaminate(train: list[dict], holdout: list[dict], n: int = 13) -> list[dict]:
    """Drop any training example sharing a 13-gram with the holdout set.

    Do this MECHANICALLY. 'We were careful' is not a decontamination method.
    """
    banned = set()
    for ex in holdout:
        banned |= shingles(ex["input"] + " " + ex["output"], n)
    return [ex for ex in train
            if not (shingles(ex["input"] + " " + ex["output"], n) & banned)]

def audit(examples: list[dict], label_key="label") -> dict:
    """Run before every training job. Cheap, and catches most dataset disasters."""
    labels = Counter(ex.get(label_key) for ex in examples if label_key in ex)
    lens = sorted(len(ex["output"]) for ex in examples)
    return {"n": len(examples),
            "label_distribution": dict(labels),
            "output_len_p50": lens[len(lens)//2] if lens else 0,
            "output_len_p95": lens[int(len(lens)*0.95)] if lens else 0,
            "refusal_share": sum(1 for e in examples
                                if e.get("is_refusal")) / max(len(examples), 1)}
