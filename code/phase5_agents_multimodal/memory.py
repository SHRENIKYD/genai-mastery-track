"""Module 5.3 — Memory & State

GenAI Mastery Track · Phase 5
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-5-*.html.
"""

COMPACT_PROMPT = """Summarize the completed work below for an agent that will continue.

Preserve exactly and completely:
- every action that changed state (what, when, identifier, outcome)
- facts discovered that the remaining work depends on
- what has been ruled out, and why
- open questions and blockers

Omit: reasoning that led nowhere, redundant observations, raw tool payloads.
Write as a compact structured ledger, not prose."""

def compact(call, messages: list[dict], keep_recent: int = 6) -> list[dict]:
    system, objective = messages[0], messages[1]      # NEVER summarized
    middle, recent = messages[2:-keep_recent], messages[-keep_recent:]
    if len(middle) < 4:
        return messages

    ledger = call([{"role": "system", "content": COMPACT_PROMPT},
                   {"role": "user", "content": render(middle)}], temperature=0).text
    return [system, objective,
            {"role": "user", "content": f"<work_so_far>\n{ledger}\n</work_so_far>"},
            *recent]


import math, time

class MemoryStore:
    """Episodic + semantic with recency decay, conflict resolution, and deletion."""

    def __init__(self, embed, half_life_days: float = 30.0):
        self.embed, self.half_life = embed, half_life_days
        self.items: list[dict] = []

    def write(self, user_id: str, text: str, kind: str, key: str | None = None):
        # Semantic memories with the same key SUPERSEDE — they do not accumulate.
        if kind == "semantic" and key:
            self.items = [i for i in self.items
                          if not (i["user"] == user_id and i.get("key") == key)]
        self.items.append({"user": user_id, "text": text, "kind": kind,
                           "key": key, "t": time.time(), "v": self.embed(text)})

    def recall(self, user_id: str, query: str, k: int = 5) -> list[dict]:
        qv, now = self.embed(query), time.time()
        scored = []
        for i in self.items:
            if i["user"] != user_id:        # tenant isolation, enforced here
                continue
            age_days = (now - i["t"]) / 86400
            decay = 0.5 ** (age_days / self.half_life)
            relevance = float(qv @ i["v"])
            # Semantic facts do not decay; episodes do.
            scored.append((relevance * (1.0 if i["kind"] == "semantic" else decay), i))
        return [i for _, i in sorted(scored, key=lambda x: -x[0])[:k]]

    def forget(self, user_id: str, key: str | None = None):
        """A deletion path that exists from day one, not added after a DSR arrives."""
        self.items = [i for i in self.items
                      if not (i["user"] == user_id and (key is None or i.get("key") == key))]
