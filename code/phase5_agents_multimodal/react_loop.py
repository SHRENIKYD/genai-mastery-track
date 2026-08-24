"""Module 5.2 — The ReAct Loop, Hand-Built

GenAI Mastery Track · Phase 5
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-5-*.html.
"""

import hashlib, json, time
from dataclasses import dataclass, field

@dataclass
class Budget:
    max_steps: int = 12
    max_seconds: float = 120.0
    max_cost_usd: float = 0.50
    started: float = field(default_factory=time.monotonic)
    steps: int = 0
    cost: float = 0.0

    def exceeded(self) -> str | None:
        if self.steps >= self.max_steps:                   return "step budget"
        if time.monotonic() - self.started > self.max_seconds: return "time budget"
        if self.cost >= self.max_cost_usd:                 return "cost budget"
        return None

def run_agent(call, registry, system: str, task: str, *,
              user_id: str, run_id: str, budget: Budget, emit=print) -> dict:
    """ReAct with real termination. ~90 lines is all a production loop needs."""
    messages = [{"role": "system", "content": system},
                {"role": "user",   "content": task}]
    seen: dict[str, int] = {}

    while True:
        if (reason := budget.exceeded()):
            return {"status": "halted", "reason": reason,
                    "steps": budget.steps, "messages": messages}

        resp = call(messages, tools=registry.schemas(), temperature=0)
        budget.steps += 1
        budget.cost  += resp.cost
        messages.append(resp.message)
        emit({"event": "step", "run_id": run_id, "n": budget.steps,
              "cost": round(budget.cost, 4)})

        if not resp.tool_calls:                       # plain text => the model is done
            return {"status": "done", "answer": resp.text,
                    "steps": budget.steps, "messages": messages}

        for tc in resp.tool_calls:
            if tc.name == "finish":
                return {"status": "done", "answer": tc.args.get("answer"),
                        "steps": budget.steps, "messages": messages}

            # Thrash detection: same tool, same args, repeatedly.
            sig = hashlib.sha256(
                json.dumps([tc.name, tc.args], sort_keys=True).encode()).hexdigest()[:12]
            seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] >= 3:
                return {"status": "halted", "reason": f"loop on {tc.name}",
                        "steps": budget.steps, "messages": messages}

            result = registry.call(tc.name, tc.args, user_id=user_id, run_id=run_id)
            emit({"event": "tool", "run_id": run_id, "name": tc.name,
                  "status": result.status})

            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": result.content})

            if result.status == "fatal" and not registry.tools[tc.name].optional:
                return {"status": "failed", "reason": result.content,
                        "steps": budget.steps, "messages": messages}

        if budget.steps % 8 == 0:                     # compaction — Module 5.3
            messages = compact(call, messages, keep_recent=6)
