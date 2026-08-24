"""Module 6.1 — Threat Model for LLM Systems

GenAI Mastery Track · Phase 6
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-6-*.html.
"""

from dataclasses import dataclass

@dataclass
class RouteThreatProfile:
    """Run this over every route and agent. It is a five-minute check that
    finds the exfiltration paths nobody drew on the architecture diagram."""
    name: str
    reads_private_data: bool
    ingests_untrusted_content: bool
    can_send_outbound: bool          # INCLUDING rendered links and images
    has_irreversible_actions: bool
    outbound_channels: list[str]

    @property
    def trifecta(self) -> bool:
        return (self.reads_private_data and
                self.ingests_untrusted_content and
                self.can_send_outbound)

    def findings(self) -> list[str]:
        out = []
        if self.trifecta:
            out.append("CRITICAL: lethal trifecta. Remove one leg — split the agent, "
                       "drop the outbound channel, or quarantine untrusted content.")
        if self.ingests_untrusted_content and self.has_irreversible_actions:
            out.append("HIGH: untrusted input can reach an irreversible action. "
                       "Require human approval on that action.")
        for ch in self.outbound_channels:
            if ch in {"markdown_images", "rendered_links", "arbitrary_http"}:
                out.append(f"HIGH: {ch} is an exfiltration channel. Allowlist or strip.")
        return out or ["no structural finding — proceed to control review"]


# A support agent that reads customer records, ingests inbound email, and
# renders markdown replies is the trifecta — a very common accidental design.
RouteThreatProfile("support_triage", True, True, True, True,
                   ["markdown_images", "outbound_email"]).findings()
