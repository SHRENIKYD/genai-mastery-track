"""Module 5.4 — Multi-Agent Orchestration

GenAI Mastery Track · Phase 5
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-5-*.html.
"""

from pydantic import BaseModel, Field
import asyncio

class Handoff(BaseModel):
    """Typed contract between agents. Constraints cannot be lost in prose."""
    objective: str
    constraints: list[str] = Field(default_factory=list)   # MUST survive the hop
    facts_established: list[str] = Field(default_factory=list)
    ruled_out: list[str] = Field(default_factory=list)
    deadline_utc: str | None = None
    budget_remaining_usd: float
    trace_id: str                                          # one ID across every agent

class SharedBudget:
    """One pool for the whole fleet. Per-agent caps do not bound the total."""
    def __init__(self, total_usd: float):
        self.total, self.spent = total_usd, 0.0
        self._lock = asyncio.Lock()

    async def charge(self, amount: float) -> bool:
        async with self._lock:
            if self.spent + amount > self.total:
                return False                     # global kill switch
            self.spent += amount
            return True

async def fan_out(workers, handoff: Handoff, budget: SharedBudget, per_worker_usd: float):
    """Parallel research with a shared budget and no unbounded recursion."""
    async def one(w):
        if not await budget.charge(per_worker_usd):
            return {"worker": w.name, "status": "skipped", "reason": "budget"}
        try:
            return await w.run(handoff.model_copy(
                update={"budget_remaining_usd": budget.total - budget.spent}))
        except Exception as e:
            return {"worker": w.name, "status": "error", "error": str(e)}

    results = await asyncio.gather(*(one(w) for w in workers))
    ok = [r for r in results if r.get("status") == "ok"]
    return {"results": results, "usable": len(ok), "spent": round(budget.spent, 3),
            "partial": len(ok) < len(workers)}   # synthesis must know it is partial
