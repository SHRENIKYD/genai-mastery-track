"""Module 3.5 — Re-ranking & Context Assembly

GenAI Mastery Track · Phase 3
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-3-*.html.
"""

import numpy as np

def mmr(cand_vecs, cand_scores, k=6, lam=0.7):
    """Select k results balancing relevance against redundancy."""
    selected, remaining = [], list(range(len(cand_scores)))
    while remaining and len(selected) < k:
        if not selected:
            best = max(remaining, key=lambda i: cand_scores[i])
        else:
            S = cand_vecs[selected]
            best = max(remaining, key=lambda i:
                       lam * cand_scores[i] - (1 - lam) * float((S @ cand_vecs[i]).max()))
        selected.append(best); remaining.remove(best)
    return selected


def assemble(chunks, budget_tokens: int, count) -> str:
    """Best-first, second-best LAST: the U-shaped attention curve of Module 1.4."""
    kept, used = [], 0
    for c in chunks:
        block = (f"<doc id=\"{c.chunk_id}\" source=\"{c.source_uri}\" "
                 f"date=\"{c.effective_from}\">\n{c.text}\n</doc>")
        n = count(block)
        if used + n > budget_tokens:
            break
        kept.append(block); used += n

    if len(kept) >= 3:                  # strongest at both edges, weakest in the middle
        head, *middle, tail = kept
        kept = [head] + middle[::-1] + [tail]
    return "\n\n".join(kept)


def verify_citations(answer: str, cited_ids: list[str], chunks_by_id: dict, entails) -> dict:
    """Turn citation from decoration into a control: check each claim is supported."""
    problems = []
    for cid in cited_ids:
        if cid not in chunks_by_id:
            problems.append(f"cited unknown chunk {cid}");  continue
        if not entails(premise=chunks_by_id[cid].text, hypothesis=answer):
            problems.append(f"claim not supported by {cid}")
    uncited = not cited_ids and len(answer.split()) > 25
    return {"ok": not problems and not uncited,
            "problems": problems + (["substantive answer with no citation"] if uncited else [])}
