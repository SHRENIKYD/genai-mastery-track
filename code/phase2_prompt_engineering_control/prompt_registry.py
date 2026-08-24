"""Module 2.1 — The System Prompt as Interface Contract

GenAI Mastery Track · Phase 2
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-2-*.html.
"""

from dataclasses import dataclass, field
import hashlib, json, re

VOLATILE = re.compile(r"\{\{\s*(now|today|timestamp|request_id|uuid|random)", re.I)

@dataclass(frozen=True)
class Prompt:
    name: str
    version: str                      # semver; bump on ANY text change
    stable: str                       # cacheable prefix
    volatile_template: str = ""      # per-request tail
    params: dict = field(default_factory=dict)   # temp/top_p travel WITH the text

    @property
    def fingerprint(self) -> str:
        """Identity of the deployed behaviour. Log this on every response."""
        blob = json.dumps({"s": self.stable, "v": self.volatile_template,
                           "p": self.params}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def lint(self) -> list[str]:
        issues = []
        if VOLATILE.search(self.stable):
            issues.append("CACHE: volatile token in the stable prefix -> 0% cache hit rate")
        if self.stable.count("\n- ") > 20:
            issues.append("BUDGET: >20 rules; move constraints into schema or tools")
        if "do not" in self.stable.lower() and "instead" not in self.stable.lower():
            issues.append("STYLE: prohibition without a replacement behaviour")
        return issues

    def render(self, **kw) -> list[dict]:
        return [{"role": "system", "content": self.stable},
                {"role": "user", "content": self.volatile_template.format(**kw)}]
