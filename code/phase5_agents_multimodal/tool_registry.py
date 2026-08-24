"""Module 5.1 — Tool Calling as API Design

GenAI Mastery Track · Phase 5
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-5-*.html.
"""

from dataclasses import dataclass
from typing import Callable, Literal
import hashlib, json

@dataclass
class ToolResult:
    status: Literal["ok", "retryable", "fatal"]
    content: str                # what the model sees — summarized, not a raw blob
    data: dict | None = None   # what your code sees

@dataclass
class Tool:
    name: str
    description: str            # includes WHEN NOT TO USE and side effects
    schema: dict                # JSON Schema, enums over free strings
    fn: Callable
    mutating: bool = False
    requires_approval: bool = False

class ToolRegistry:
    def __init__(self, tools: list[Tool], authorize: Callable[[str, str, dict], bool]):
        self.tools = {t.name: t for t in tools}
        self.authorize = authorize          # (user_id, tool_name, args) -> bool
        self._done: dict[str, ToolResult] = {}

    def _idem_key(self, name: str, args: dict, run_id: str) -> str:
        blob = json.dumps({"t": name, "a": args, "r": run_id}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def call(self, name: str, args: dict, *, user_id: str, run_id: str) -> ToolResult:
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult("fatal",
                f"No tool named '{name}'. Available: {sorted(self.tools)}")

        # Re-authorize as the USER, never as the service. Module 6.1.
        if not self.authorize(user_id, name, args):
            return ToolResult("fatal",
                f"You are not permitted to call {name} for these arguments.")

        try:
            validate(args, tool.schema)                  # jsonschema or pydantic
        except ValidationError as e:
            # A message the model can ACT on, not a status code.
            return ToolResult("retryable",
                f"Invalid arguments for {name}: {e.message}. "
                f"Expected: {json.dumps(tool.schema['properties'], indent=0)[:400]}. "
                f"Correct the arguments and call again.")

        if tool.mutating:
            key = self._idem_key(name, args, run_id)
            if key in self._done:                      # retry => no double effect
                return self._done[key]

        try:
            result = tool.fn(**args)
        except TransientError as e:
            return ToolResult("retryable", f"Temporary failure: {e}. Safe to retry once.")
        except Exception as e:
            return ToolResult("fatal", f"{name} failed permanently: {e}. Do not retry.")

        out = ToolResult("ok", summarize_for_model(result), data=result)
        if tool.mutating:
            self._done[key] = out
        return out
