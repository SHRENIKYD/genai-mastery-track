"""Module 3.2 — Chunking Strategies

GenAI Mastery Track · Phase 3
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-3-*.html.
"""

import re

CONTEXT_PROMPT = """<document>{doc}</document>

Here is a chunk from that document:
<chunk>{chunk}</chunk>

Write 1-2 short sentences situating this chunk within the document, so it can be
understood and retrieved on its own. Resolve pronouns and name the subject, the
section, and any date the chunk depends on. Output only those sentences."""

def contextualize(call, doc: str, chunks: list[str]) -> list[str]:
    """Document goes FIRST so it forms the cached prefix (Module 1.4)."""
    out = []
    for c in chunks:
        ctx = call(CONTEXT_PROMPT.format(doc=doc, chunk=c), temperature=0, max_tokens=80)
        out.append(f"{ctx.strip()}\n\n{c}")
    return out


SEPARATORS = ["\n## ", "\n### ", "\n\n", "\n", ". ", " "]

def recursive_split(text: str, max_tok: int, count, seps=SEPARATORS) -> list[str]:
    """Split at the largest separator that keeps pieces under budget."""
    if count(text) <= max_tok or not seps:
        return [text]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return recursive_split(text, max_tok, count, rest)

    out, buf = [], ""
    for p in parts:
        candidate = (buf + sep + p) if buf else p
        if count(candidate) <= max_tok:
            buf = candidate
        else:
            if buf: out.append(buf)
            buf = p if count(p) <= max_tok else None
            if buf is None:
                out.extend(recursive_split(p, max_tok, count, rest)); buf = ""
    if buf: out.append(buf)
    return out
