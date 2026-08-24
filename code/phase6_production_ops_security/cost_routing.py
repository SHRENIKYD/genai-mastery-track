"""Module 6.4 — Cost & Latency Engineering

GenAI Mastery Track · Phase 6
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-6-*.html.
"""

from dataclasses import dataclass, field
import time

@dataclass
class Tier:
    name: str
    call: "callable"
    cost_per_1k_in: float
    cost_per_1k_out: float

@dataclass
class SpendGuard:
    """Denial of wallet is a security control as much as a cost one (6.1)."""
    daily_cap_usd: float
    per_request_cap_usd: float
    spent_today: float = 0.0
    on_breach: str = "degrade"          # degrade | reject — never "unbounded"

    def allow(self, estimated: float) -> tuple[bool, str]:
        if estimated > self.per_request_cap_usd:
            return False, "per-request cap"
        if self.spent_today + estimated > self.daily_cap_usd:
            return False, "daily cap"
        return True, "ok"

def cascade(tiers: list[Tier], prompt: str, confident, guard: SpendGuard) -> dict:
    """Cheap first, escalate on low confidence. Track the escalation rate —
    it is the metric that decides whether this design is worth having."""
    trace, spent = [], 0.0
    for i, tier in enumerate(tiers):
        ok, reason = guard.allow(spent + 0.01)
        if not ok:
            return {"status": "degraded", "reason": reason, "trace": trace}

        t0 = time.monotonic()
        r = tier.call(prompt)
        cost = (r.in_tokens * tier.cost_per_1k_in
                + r.out_tokens * tier.cost_per_1k_out) / 1000
        spent += cost
        guard.spent_today += cost
        trace.append({"tier": tier.name, "cost": round(cost, 5),
                      "ms": round((time.monotonic() - t0) * 1000)})

        if confident(r) or i == len(tiers) - 1:
            return {"status": "ok", "answer": r, "escalations": i,
                    "total_cost": round(spent, 5), "trace": trace}

def cost_per_completed_task(total_spend: float, completed: int, escalated_to_human: int,
                            human_cost_per_case: float) -> dict:
    """The only unit that means anything. A cheap call that fails twice is expensive."""
    human = escalated_to_human * human_cost_per_case
    return {"model_only": round(total_spend / max(completed, 1), 4),
            "all_in": round((total_spend + human) / max(completed, 1), 4),
            "automation_rate": round(completed / max(completed + escalated_to_human, 1), 3)}
