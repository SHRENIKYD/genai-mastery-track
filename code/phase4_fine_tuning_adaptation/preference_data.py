"""Module 4.5 — Preference Optimization

GenAI Mastery Track · Phase 4
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-4-*.html.
"""

from dataclasses import dataclass

@dataclass
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str
    annotator: str
    reason: str            # "rejected rambles" — makes review and audit possible

def length_bias_report(pairs: list[PreferencePair]) -> dict:
    """If chosen is systematically longer, you are about to train verbosity."""
    longer = sum(1 for p in pairs if len(p.chosen) > len(p.rejected))
    ratio  = sum(len(p.chosen) / max(len(p.rejected), 1) for p in pairs) / len(pairs)
    return {"chosen_longer_share": round(longer / len(pairs), 3),
            "mean_length_ratio": round(ratio, 2),
            "verdict": "LENGTH BIAS — rebalance or control for length"
                       if longer / len(pairs) > 0.65 else "acceptable"}

def agreement(pairs_a: list[PreferencePair], pairs_b: list[PreferencePair]) -> float:
    """Two annotators on the same prompts. Below ~0.7 the labels are noise."""
    same = sum(1 for a, b in zip(pairs_a, pairs_b) if a.chosen == b.chosen)
    return same / max(len(pairs_a), 1)

# DPO config sketch — beta is the single most consequential knob.
#   beta 0.1  : policy free to move; risk of drifting from base capabilities
#   beta 0.5  : tightly anchored to the reference; slower, safer adaptation
#   Always evaluate general capability after DPO, not just preference win-rate.
