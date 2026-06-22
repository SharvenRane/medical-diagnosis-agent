"""Shared data structures for the diagnosis agent.

These are plain dataclasses with no heavy dependencies so they can be
imported and constructed cheaply in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolCall:
    """A request from the planner to run a named tool with arguments."""

    tool: str
    args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    """The structured output of running a tool."""

    tool: str
    ok: bool
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class Observation:
    """One step in the agent transcript: the call that was made and its result."""

    call: ToolCall
    result: ToolResult


@dataclass
class Diagnosis:
    """The final structured answer the agent commits to."""

    label: str
    confidence: float
    rationale: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    steps: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "rationale": self.rationale,
            "evidence": self.evidence,
            "steps": self.steps,
        }


@dataclass
class PlannerDecision:
    """What the planner wants the loop to do next.

    Exactly one of ``call`` or ``final`` is set. When ``final`` is set the
    loop stops and returns the diagnosis.
    """

    call: Optional[ToolCall] = None
    final: Optional[Diagnosis] = None
    thought: str = ""

    def is_final(self) -> bool:
        return self.final is not None
