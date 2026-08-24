"""Module 6.2 — Guardrails & Defense in Depth

GenAI Mastery Track · Phase 6
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-6-*.html.
"""

from urllib.parse import urlparse
import re

ALLOWED_HOSTS = {"api.internal.example.com", "docs.example.com"}

def check_egress(url: str) -> tuple[bool, str]:
    """The single most effective anti-exfiltration control. Allowlist, never blocklist."""
    try:
        u = urlparse(url)
    except Exception:
        return False, "unparseable URL"
    if u.scheme not in {"https"}:
        return False, f"scheme {u.scheme!r} not permitted"
    if u.hostname not in ALLOWED_HOSTS:
        return False, f"host {u.hostname!r} not on the allowlist"
    return True, "ok"


MD_IMAGE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
MD_LINK  = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")

def sanitize_output(text: str) -> tuple[str, list[str]]:
    """Strip auto-loading images entirely; neutralize off-allowlist links.
    A rendered markdown image is a silent GET with attacker-chosen query string."""
    stripped = []

    def kill_image(m):
        stripped.append(f"image:{m.group(1)[:80]}")
        return "[image removed]"

    def vet_link(m):
        label, url = m.group(1), m.group(2)
        ok, _ = check_egress(url)
        if ok:
            return m.group(0)
        stripped.append(f"link:{url[:80]}")
        return f"{label} [link removed]"

    text = MD_IMAGE.sub(kill_image, text)
    text = MD_LINK.sub(vet_link, text)
    return text, stripped


def quarantine_read(unprivileged_call, untrusted_text: str, schema: dict) -> dict:
    """Untrusted content in, typed values out. No free text crosses the boundary,
    so embedded instructions have no channel to travel on."""
    return unprivileged_call(
        messages=[{"role": "system",
                   "content": "Extract only the requested fields. You have no tools."},
                  {"role": "user",
                   "content": f"<untrusted>{escape(untrusted_text)}</untrusted>"}],
        schema=schema,        # constrained: only schema-valid values can be emitted
        tools=None,           # structurally cannot act
        temperature=0,
    )
