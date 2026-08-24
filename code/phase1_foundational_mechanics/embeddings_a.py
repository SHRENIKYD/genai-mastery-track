"""Module 1.2 — Embeddings & Vector Semantics

GenAI Mastery Track · Phase 1
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-1-*.html.
"""

# Measure your corpus's baseline before trusting any threshold.
import numpy as np

def normalize(X: np.ndarray) -> np.ndarray:
    return X / np.linalg.norm(X, axis=-1, keepdims=True).clip(min=1e-12)

def anisotropy_baseline(embeddings: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Mean similarity between RANDOM pairs. This is your true zero point."""
    rng = np.random.default_rng(seed)
    X = normalize(embeddings)
    i = rng.integers(0, len(X), n)
    j = rng.integers(0, len(X), n)
    keep = i != j
    sims = np.sum(X[i[keep]] * X[j[keep]], axis=1)
    return {"mean": float(sims.mean()),
            "p95": float(np.percentile(sims, 95)),
            "p99": float(np.percentile(sims, 99))}

# If mean=0.78 and p99=0.91, then "0.80 is a strong match" is nonsense.
# Threshold on the p99 of random pairs, or better: rank, don't threshold.
