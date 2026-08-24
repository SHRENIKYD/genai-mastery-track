"""Module 2.4 — Structured Output & Constrained Decoding

GenAI Mastery Track · Phase 2
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-2-*.html.
"""

from pydantic import BaseModel, Field, ValidationError
from typing import Literal
import json

class InvoiceExtraction(BaseModel):
    # --- evidence first: these condition everything below ---
    vendor_span:  str | None = Field(None, description="Verbatim text naming the vendor")
    total_span:   str | None = Field(None, description="Verbatim text showing the total")
    # --- then the extracted values ---
    vendor_name:  str | None = Field(None, description="Legal entity name; null if absent")
    invoice_date: str | None = Field(None, description="ISO 8601 issue date, NOT the due date")
    total_amount: float | None = Field(None, description="Grand total incl. tax")
    currency:     Literal["USD","EUR","GBP","INR","UNKNOWN"] = "UNKNOWN"
    # --- then the routing decision, conditioned on all of the above ---
    completeness: Literal["complete","partial","unreadable"]

def extract(call, document: str, max_repairs: int = 2) -> dict:
    """Validate, repair with the actual error, escalate. Never loop forever."""
    messages = [{"role": "user", "content": document}]

    for attempt in range(max_repairs + 1):
        raw = call(messages, schema=InvoiceExtraction.model_json_schema(), temperature=0)
        try:
            parsed = InvoiceExtraction.model_validate_json(raw)
        except ValidationError as e:
            if attempt == max_repairs:
                return {"status": "escalate", "reason": "schema_invalid", "errors": e.errors()}
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user",
                          "content": f"Validation failed: {e.errors()}. Return corrected JSON only."}]
            continue

        # Semantic checks — the part constrained decoding cannot do for you.
        problems = []
        for span in (parsed.vendor_span, parsed.total_span):
            if span and span not in document:
                problems.append(f"span not found in source: {span[:40]!r}")
        if parsed.total_amount is not None and parsed.total_amount < 0:
            problems.append("negative total")

        if problems or parsed.completeness != "complete":
            return {"status": "review", "data": parsed.model_dump(), "problems": problems}
        return {"status": "ok", "data": parsed.model_dump()}
