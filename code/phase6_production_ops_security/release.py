"""Module 6.6 — Release Engineering for Nondeterministic Systems

GenAI Mastery Track · Phase 6
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-6-*.html.
"""

from dataclasses import dataclass

@dataclass(frozen=True)
class ReleaseArtifact:
    """Everything that changes behaviour, versioned together. Rollback restores
    ALL of it — an application rollback alone leaves the prompt store ahead."""
    prompt_fingerprint: str
    params: dict
    model: str
    model_version: str          # PINNED. Never "latest".
    retrieval_config_hash: str
    tool_schema_hash: str

ROLLBACK_TRIGGERS = {
    "eval_score":      lambda c, b: c["eval_score"]   < b["eval_score"] - 0.03,
    "error_rate":     lambda c, b: c["error_rate"]   > b["error_rate"] * 1.5,
    "p95_latency":    lambda c, b: c["p95_ms"]       > b["p95_ms"] * 1.3,
    "cost_per_task":  lambda c, b: c["cost_task"]    > b["cost_task"] * 1.25,
    "refusal_rate":   lambda c, b: abs(c["refusal"] - b["refusal"]) > 0.05,
    "business":       lambda c, b: c["resolution_rate"] < b["resolution_rate"] - 0.02,
}

def canary_check(candidate: dict, baseline: dict, min_samples: int = 200) -> dict:
    """Automatic rollback. A human noticing at 3am is not a control."""
    if candidate["n"] < min_samples:
        return {"action": "wait", "reason": f"only {candidate['n']} samples"}
    fired = [name for name, t in ROLLBACK_TRIGGERS.items() if t(candidate, baseline)]
    if fired:
        return {"action": "rollback", "triggers": fired}
    return {"action": "promote", "triggers": []}


TRIAGE = [
    ("Did the provider change the model?",      "pin the previous version; re-baseline"),
    ("Did we deploy a prompt/param/tool change?", "roll back the full artifact"),
    ("Did the index or chunking change?",        "roll back the retrieval config"),
    ("Is the provider degraded?",                "fail over to the secondary provider"),
    ("Has the input distribution shifted?",      "widen routing; escalate to human handling"),
    ("Is it one tenant or all tenants?",         "scope the mitigation before broadening it"),
]
