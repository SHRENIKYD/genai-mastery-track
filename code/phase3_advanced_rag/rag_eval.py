"""Module 3.6 — Evaluation: Making RAG a Measured System

GenAI Mastery Track · Phase 3
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-3-*.html.
"""

import math

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant: return 1.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)

def mrr(retrieved: list[str], relevant: set[str]) -> float:
    for i, d in enumerate(retrieved, 1):
        if d in relevant: return 1.0 / i
    return 0.0

def ndcg_at_k(retrieved: list[str], grades: dict[str, float], k: int) -> float:
    dcg  = sum(grades.get(d, 0.0) / math.log2(i + 1) for i, d in enumerate(retrieved[:k], 1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0

def evaluate(pipeline, golden: list[dict], k=10) -> dict:
    """Retrieval and generation scored separately, plus refusal behaviour."""
    R, M, refusal_ok, faith = [], [], [], []
    for case in golden:
        res = pipeline(case["question"])
        ids = [c.chunk_id for c in res["chunks"]]
        relevant = set(case.get("relevant_chunk_ids", []))

        if case["answerable"]:
            R.append(recall_at_k(ids, relevant, k))
            M.append(mrr(ids, relevant))
            faith.append(res["faithfulness"])
        else:
            refusal_ok.append(res["refused"])       # the category everyone forgets

    return {"recall@k":    sum(R) / max(len(R), 1),
            "mrr":         sum(M) / max(len(M), 1),
            "faithfulness": sum(faith) / max(len(faith), 1),
            "refusal_rate": sum(refusal_ok) / max(len(refusal_ok), 1),
            "n_answerable": len(R), "n_unanswerable": len(refusal_ok)}
