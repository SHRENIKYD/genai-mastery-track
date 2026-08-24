"""Module 3.1 — Ingestion & Document Understanding

GenAI Mastery Track · Phase 3
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-3-*.html.
"""

from dataclasses import dataclass, field
import hashlib, datetime as dt

@dataclass
class Chunk:
    doc_id: str
    chunk_id: str                       # stable across re-runs: doc_id + ordinal
    text: str
    section_path: list[str]             # ["Refund Policy", "Exceptions", "EU"]
    acl: frozenset[str]                 # group IDs permitted to retrieve this
    source_uri: str
    effective_from: dt.date | None = None
    expires_at: dt.date | None = None
    doc_type: str = "unknown"
    page: int | None = None
    embedding_model: str = ""
    chunker_version: str = ""
    content_hash: str = field(init=False, default="")

    def __post_init__(self):
        self.content_hash = hashlib.sha256(self.text.encode()).hexdigest()[:16]

    def is_current(self, on: dt.date | None = None) -> bool:
        on = on or dt.date.today()
        return ((self.effective_from is None or self.effective_from <= on) and
                (self.expires_at     is None or self.expires_at     >= on))

def ingest_key(doc_id: str, raw: bytes, chunker_version: str, model: str) -> str:
    """Idempotency key. Same inputs => same key => skip. Change any => re-ingest."""
    h = hashlib.sha256()
    for part in (doc_id.encode(), raw, chunker_version.encode(), model.encode()):
        h.update(part); h.update(b"|")
    return h.hexdigest()
