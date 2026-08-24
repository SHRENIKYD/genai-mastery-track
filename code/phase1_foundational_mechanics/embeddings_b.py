"""Module 1.2 — Embeddings & Vector Semantics

GenAI Mastery Track · Phase 1
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-1-*.html.
"""

def matryoshka(X: np.ndarray, dims: int) -> np.ndarray:
    """Truncate then RE-NORMALIZE. Skipping the re-normalize is the classic bug."""
    return normalize(X[..., :dims])

def index_bytes(n_vectors: int, dims: int, dtype_bytes: int = 4) -> float:
    return n_vectors * dims * dtype_bytes / 1e9   # GB, vectors only

# 50M chunks, 1536 dims, fp32  -> 307 GB
# 50M chunks,  256 dims, int8  ->  12.8 GB   (24x smaller, rerank recovers quality)
