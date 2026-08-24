"""Module 2.5 — The Sampling Control Panel

GenAI Mastery Track · Phase 2
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-2-*.html.
"""

import math
from statistics import NormalDist

def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% CI for a pass rate. Correct at 0/n and n/n, unlike Wald."""
    if n == 0:
        return (0.0, 1.0)
    p, z2 = successes / n, z * z
    denom  = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half   = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))

def paired_compare(results_a: list[bool], results_b: list[bool]) -> dict:
    """McNemar-style test on the SAME inputs. Only disagreements carry signal."""
    assert len(results_a) == len(results_b), "paired comparison needs identical inputs"
    b_only = sum(1 for a, x in zip(results_a, results_b) if x and not a)
    a_only = sum(1 for a, x in zip(results_a, results_b) if a and not x)
    disagreements = a_only + b_only
    if disagreements < 10:
        return {"verdict": "insufficient evidence", "disagreements": disagreements}
    z = (b_only - a_only) / math.sqrt(disagreements)
    p = 2 * (1 - NormalDist().cdf(abs(z)))
    return {"b_wins": b_only, "a_wins": a_only, "p_value": round(p, 4),
            "verdict": "B better" if p < 0.05 and b_only > a_only else
                       "A better" if p < 0.05 else "no significant difference"}

def variance_probe(call, prompt, check, n=20, **params) -> dict:
    """Same prompt, same params, n times. If this is unstable, nothing downstream is stable."""
    outs = [call(prompt, **params) for _ in range(n)]
    ok = sum(1 for o in outs if check(o))
    lo, hi = wilson(ok, n)
    return {"pass_rate": ok / n, "ci95": (round(lo, 3), round(hi, 3)),
            "distinct_outputs": len(set(outs))}
