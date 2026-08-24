"""Module 1.5 — Latent Space & the Sampling Surface

GenAI Mastery Track · Phase 1
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-1-*.html.
"""

# The full sampler. Every parameter you have ever set, in twenty lines.
import numpy as np

def sample(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, rng=None):
    rng = rng or np.random.default_rng()
    z = logits.astype(np.float64).copy()

    if temperature <= 0:                       # greedy: the T -> 0 limit
        return int(z.argmax())
    z /= temperature

    p = np.exp(z - z.max()); p /= p.sum()

    if top_k > 0:                              # fixed-width truncation
        cut = np.argpartition(p, -top_k)[:-top_k]
        p[cut] = 0.0

    if min_p > 0:                              # confidence-relative floor
        p[p < min_p * p.max()] = 0.0

    if top_p < 1.0:                            # nucleus truncation
        order = np.argsort(p)[::-1]
        keep = np.cumsum(p[order]) <= top_p
        keep[0] = True                          # never empty the nucleus
        p[order[~keep]] = 0.0

    p /= p.sum()                               # renormalize after every cut
    return int(rng.choice(len(p), p=p))

def entropy_bits(logits, temperature=1.0):
    """Log this. High entropy at a decision point = the model is guessing."""
    z = logits / max(temperature, 1e-6)
    p = np.exp(z - z.max()); p /= p.sum()
    return float(-(p * np.log2(p + 1e-12)).sum())
