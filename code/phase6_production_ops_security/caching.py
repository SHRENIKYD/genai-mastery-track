"""Module 6.3 — Caching

GenAI Mastery Track · Phase 6
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-6-*.html.
"""

import hashlib, json, time
import numpy as np

class TieredCache:
    def __init__(self, embed, kb_version: str, sim_threshold: float,
                 ttl_s: int = 3600, sample_rate: float = 0.02):
        self.embed, self.kb_version = embed, kb_version
        self.threshold, self.ttl, self.sample_rate = sim_threshold, ttl_s, sample_rate
        self.exact: dict[str, tuple[str, float]] = {}
        self.semantic: list[dict] = []
        self.stats = {"exact_hits": 0, "semantic_hits": 0, "misses": 0}

    def _scope(self, tenant: str, acl: frozenset) -> str:
        # Permission set is PART OF THE KEY. Not a filter applied afterwards.
        return hashlib.sha256(
            f"{tenant}|{sorted(acl)}|{self.kb_version}".encode()).hexdigest()[:16]

    def get(self, query: str, tenant: str, acl: frozenset,
            cacheable: bool = True) -> dict | None:
        if not cacheable:                      # personalized / time-sensitive route
            return None
        scope, now = self._scope(tenant, acl), time.time()

        ek = hashlib.sha256(f"{scope}|{query}".encode()).hexdigest()
        if (hit := self.exact.get(ek)) and now - hit[1] < self.ttl:
            self.stats["exact_hits"] += 1
            return {"answer": hit[0], "layer": "exact", "similarity": 1.0}

        qv = self.embed(query)
        best, best_sim = None, -1.0
        for e in self.semantic:
            if e["scope"] != scope or now - e["t"] > self.ttl:
                continue
            sim = float(qv @ e["v"])
            if sim > best_sim:
                best, best_sim = e, sim

        if best and best_sim >= self.threshold:
            self.stats["semantic_hits"] += 1
            return {"answer": best["answer"], "layer": "semantic",
                    "similarity": round(best_sim, 4),
                    "audit_sample": np.random.random() < self.sample_rate}
        self.stats["misses"] += 1
        return None

    def hit_rate(self) -> float:
        total = sum(self.stats.values())
        return (self.stats["exact_hits"] + self.stats["semantic_hits"]) / max(total, 1)
