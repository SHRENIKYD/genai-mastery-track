"""Module 5.6 — Audio & Realtime Interaction

GenAI Mastery Track · Phase 5
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-5-*.html.
"""

def truncate_on_bargein(assistant_text: str, chars_played: int) -> str:
    """History must reflect what was HEARD, not what was generated."""
    heard = assistant_text[:max(chars_played, 0)]
    cut = max(heard.rfind("."), heard.rfind("?"), heard.rfind("!"), heard.rfind(","))
    if cut > 20:
        heard = heard[:cut + 1]
    return (heard + " [interrupted]") if heard.strip() else "[interrupted before speaking]"


class LatencyBudget:
    """Measure per stage. 'It feels slow' is not a diagnosis."""
    def __init__(self, target_ms: int = 800):
        self.target, self.stages = target_ms, {}

    def record(self, stage: str, ms: float):
        self.stages[stage] = ms

    def report(self) -> dict:
        total = sum(self.stages.values())
        worst = max(self.stages, key=self.stages.get) if self.stages else None
        return {"total_ms": round(total),
                "over_budget": total > self.target,
                "worst_stage": worst,
                "breakdown": {k: round(v) for k, v in
                              sorted(self.stages.items(), key=lambda x: -x[1])}}
