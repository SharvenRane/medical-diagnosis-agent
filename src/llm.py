"""Pluggable planner backends.

The agent loop talks to a planner through a single ``plan`` method. The planner
sees the original query, the tools that exist, and the transcript so far, then
returns a :class:`PlannerDecision` that either asks for one more tool call or
commits to a final diagnosis.

The default backend is a deterministic rule based stub. It needs no API key and
no network, so the whole agent is testable offline. A real language model can be
dropped in by implementing the same ``plan`` interface, which is why the loop
never imports any concrete LLM client directly.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Protocol

from .types import Diagnosis, Observation, PlannerDecision, ToolCall


class Planner(Protocol):
    """The contract every planner backend implements."""

    def plan(
        self,
        query: str,
        tool_names: List[str],
        observations: List[Observation],
        context: Dict[str, Any],
    ) -> PlannerDecision:
        ...


def _seen_tools(observations: List[Observation]) -> Dict[str, Observation]:
    """Map tool name to its most recent successful observation."""

    out: Dict[str, Observation] = {}
    for obs in observations:
        if obs.result.ok:
            out[obs.call.tool] = obs
    return out


# Words in a query that signal the user cares about size or extent. When these
# appear and a mask is available the planner will reach for the measurement tool.
_MEASURE_HINTS = (
    "size",
    "measure",
    "measurement",
    "how big",
    "how large",
    "diameter",
    "area",
    "extent",
    "dimension",
    "grow",
)


class RuleBasedPlanner:
    """A transparent, deterministic planner.

    Policy, in order:

    1. If the image classifier exists and has not run yet, run it. The label is
       the spine of any diagnosis so it always goes first.
    2. If the query asks about size or extent and a mask is available and the
       measurement tool has not run yet, run it.
    3. Otherwise commit to a final diagnosis built from whatever evidence has
       been gathered.

    The classifier confidence drives the headline confidence. When a
    measurement is present it is folded into the rationale and evidence, and a
    large lesion nudges confidence upward because two independent reads agree.
    """

    def __init__(self, measure_area_threshold: int = 60) -> None:
        self.measure_area_threshold = measure_area_threshold

    def _wants_measurement(self, query: str) -> bool:
        q = query.lower()
        return any(hint in q for hint in _MEASURE_HINTS)

    def plan(
        self,
        query: str,
        tool_names: List[str],
        observations: List[Observation],
        context: Dict[str, Any],
    ) -> PlannerDecision:
        seen = _seen_tools(observations)
        has_classifier = "image_classifier" in tool_names
        has_measure = "measure_lesion" in tool_names
        mask_available = context.get("mask") is not None
        image_available = context.get("image") is not None

        # Step 1: classify first.
        if has_classifier and image_available and "image_classifier" not in seen:
            return PlannerDecision(
                call=ToolCall("image_classifier", {"image": context["image"]}),
                thought="No label yet, run the image classifier first.",
            )

        # Step 2: measure if the question is quantitative and we can.
        wants_measure = self._wants_measurement(query)
        if (
            has_measure
            and mask_available
            and wants_measure
            and "measure_lesion" not in seen
        ):
            return PlannerDecision(
                call=ToolCall("measure_lesion", {"mask": context["mask"]}),
                thought="Question is about size, run the measurement tool.",
            )

        # Step 3: decide.
        return PlannerDecision(
            final=self._finalize(query, seen, len(observations)),
            thought="Enough evidence gathered, commit to a diagnosis.",
        )

    def _finalize(
        self,
        query: str,
        seen: Dict[str, Observation],
        steps: int,
    ) -> Diagnosis:
        evidence: Dict[str, Any] = {}
        label = "indeterminate"
        confidence = 0.0
        rationale_parts: List[str] = []

        clf = seen.get("image_classifier")
        if clf is not None:
            label = clf.result.data["label"]
            confidence = float(clf.result.data["confidence"])
            evidence["classifier"] = clf.result.data
            rationale_parts.append(
                f"The image classifier reads {label} at "
                f"{confidence:.0%} probability."
            )
        else:
            rationale_parts.append(
                "No image was available, so no classifier label was produced."
            )

        meas = seen.get("measure_lesion")
        if meas is not None:
            area = meas.result.data.get("area", 0)
            diam = meas.result.data.get("equivalent_diameter", 0.0)
            evidence["measurement"] = meas.result.data
            rationale_parts.append(
                f"The lesion measures {area} pixels in area with an "
                f"equivalent diameter of {diam:.1f} pixels."
            )
            if clf is not None and area >= self.measure_area_threshold:
                # Two reads agree the finding is substantial, raise confidence
                # but keep it below certainty.
                confidence = min(0.99, confidence + 0.05)
                rationale_parts.append(
                    "The measured extent is large, which supports the label."
                )

        rationale = " ".join(rationale_parts)
        return Diagnosis(
            label=label,
            confidence=confidence,
            rationale=rationale,
            evidence=evidence,
            steps=steps,
        )


class ScriptedPlanner:
    """A planner that replays a fixed list of decisions.

    Useful for tests that want to drive the loop through an exact sequence and
    for demonstrating that the loop honours whatever a backend returns. When the
    script is exhausted it returns the supplied fallback diagnosis.
    """

    def __init__(self, decisions: List[PlannerDecision], fallback: Diagnosis) -> None:
        self._decisions = list(decisions)
        self._fallback = fallback
        self._i = 0

    def plan(
        self,
        query: str,
        tool_names: List[str],
        observations: List[Observation],
        context: Dict[str, Any],
    ) -> PlannerDecision:
        if self._i < len(self._decisions):
            decision = self._decisions[self._i]
            self._i += 1
            return decision
        return PlannerDecision(final=self._fallback)
