"""Module 2.3 — Reasoning Control

GenAI Mastery Track · Phase 2
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-2-*.html.
"""

from collections import Counter

def self_consistency(call, prompt, k=5, temperature=0.7, extract=None):
    """Sample k reasoning paths, vote on the final answer.

    Temperature must be > 0: identical samples cannot vote (Module 1.5).
    Only valid when a single canonical answer exists.
    """
    answers, traces = [], []
    for _ in range(k):
        out = call(prompt, temperature=temperature)
        traces.append(out)
        a = extract(out)
        if a is not None:
            answers.append(a)

    if not answers:
        return {"answer": None, "agreement": 0.0, "traces": traces}

    top, n = Counter(answers).most_common(1)[0]
    return {"answer": top,
            "agreement": n / k,          # < 0.6 => escalate, don't ship it
            "traces": traces}
