"""The agent loop: plan, call a tool, observe, decide.

The loop is deliberately small and explicit. On each iteration it asks the
planner what to do. If the planner asks for a tool call, the loop runs that
tool, records the observation, and continues. If the planner commits to a final
diagnosis, the loop stops and returns it. A step budget guards against a planner
that never decides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .llm import Planner, RuleBasedPlanner
from .tools import ToolRegistry
from .types import Diagnosis, Observation, PlannerDecision


@dataclass
class AgentRun:
    """Everything produced by a single ``run`` call."""

    diagnosis: Diagnosis
    observations: List[Observation] = field(default_factory=list)
    thoughts: List[str] = field(default_factory=list)

    def tool_sequence(self) -> List[str]:
        return [obs.call.tool for obs in self.observations]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "diagnosis": self.diagnosis.as_dict(),
            "tool_sequence": self.tool_sequence(),
            "thoughts": list(self.thoughts),
        }


class DiagnosisAgent:
    """Drives a planner and a tool registry to a structured diagnosis."""

    def __init__(
        self,
        registry: ToolRegistry,
        planner: Optional[Planner] = None,
        max_steps: int = 8,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.registry = registry
        self.planner = planner if planner is not None else RuleBasedPlanner()
        self.max_steps = max_steps

    def run(self, query: str, context: Optional[Dict[str, Any]] = None) -> AgentRun:
        """Run the loop for ``query`` over the supplied ``context``.

        ``context`` carries the raw inputs a tool might need, for example an
        ``image`` array or a ``mask`` array. The planner inspects it to decide
        which tool is worth calling.
        """

        ctx = dict(context or {})
        observations: List[Observation] = []
        thoughts: List[str] = []
        tool_names = self.registry.names()

        for _ in range(self.max_steps):
            decision = self.planner.plan(query, tool_names, observations, ctx)
            if decision.thought:
                thoughts.append(decision.thought)

            if decision.is_final():
                final = decision.final
                final.steps = len(observations)
                return AgentRun(final, observations, thoughts)

            call = decision.call
            if call is None:
                raise RuntimeError("planner returned neither a call nor a final answer")

            result = self.registry.run(call.tool, call.args)
            observations.append(Observation(call=call, result=result))

        # Step budget exhausted. Ask the planner one last time but force a
        # decision by ignoring any further tool request.
        decision = self.planner.plan(query, tool_names, observations, ctx)
        if decision.is_final():
            final = decision.final
            final.steps = len(observations)
            return AgentRun(final, observations, thoughts)

        # Planner still will not commit, fall back to a best effort summary.
        forced = self._forced_diagnosis(observations)
        return AgentRun(forced, observations, thoughts)

    def _forced_diagnosis(self, observations: List[Observation]) -> Diagnosis:
        label = "indeterminate"
        confidence = 0.0
        evidence: Dict[str, Any] = {}
        for obs in observations:
            if obs.call.tool == "image_classifier" and obs.result.ok:
                label = obs.result.data["label"]
                confidence = float(obs.result.data["confidence"])
                evidence["classifier"] = obs.result.data
        return Diagnosis(
            label=label,
            confidence=confidence,
            rationale="Step budget reached, returning best available evidence.",
            evidence=evidence,
            steps=len(observations),
        )
