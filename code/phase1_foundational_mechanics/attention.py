"""Module 1.3 — Attention, Derived From Scratch

GenAI Mastery Track · Phase 1
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-1-*.html.
"""

# Multi-head causal self-attention, complete, NumPy only.
import numpy as np

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)      # overflow guard, no math change
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def causal_mask(T: int) -> np.ndarray:
    """0 where attention is allowed, -inf where it must not look."""
    return np.triu(np.full((T, T), -np.inf), k=1)

def mha(X, Wq, Wk, Wv, Wo, n_heads: int):
    B, T, d = X.shape
    dh = d // n_heads
    assert d % n_heads == 0, "d must divide evenly into heads"

    def split(M):                                  # (B,T,d) -> (B,h,T,dh)
        return M.reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)

    Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)

    scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(dh)   # (B,h,T,T)
    scores = scores + causal_mask(T)                     # mask BEFORE softmax
    weights = softmax(scores, axis=-1)                   # rows sum to 1

    ctx = weights @ V                                    # (B,h,T,dh)
    ctx = ctx.transpose(0, 2, 1, 3).reshape(B, T, d)     # concat heads
    return ctx @ Wo, weights                          # return weights to visualize
