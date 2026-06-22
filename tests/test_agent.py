"""Behaviour tests for the agent loop and planner."""

import numpy as np
import pytest

from src.agent import DiagnosisAgent
from src.llm import RuleBasedPlanner, ScriptedPlanner
from src.synthetic import make_clear_image, make_mask, make_nodule_image
from src.tools import ToolRegistry
from src.types import Diagnosis, PlannerDecision, ToolCall


def test_agent_classifies_first_on_a_plain_query(registry):
    agent = DiagnosisAgent(registry)
    run = agent.run(
        "What is this lesion?",
        context={"image": make_nodule_image(seed=5)},
    )
    # The classifier is the right tool for a label query and runs first.
    assert run.tool_sequence() == ["image_classifier"]
    assert run.diagnosis.label == "nodule"
    assert run.diagnosis.confidence > 0.5


def test_agent_calls_measurement_for_size_questions(registry):
    agent = DiagnosisAgent(registry)
    run = agent.run(
        "How big is this nodule and what is its diameter?",
        context={
            "image": make_nodule_image(seed=3),
            "mask": make_mask(radius=6),
        },
    )
    # A size question with a mask present should reach the measurement tool,
    # and the classifier still runs first to establish the label.
    seq = run.tool_sequence()
    assert seq == ["image_classifier", "measure_lesion"]
    assert "measurement" in run.diagnosis.evidence
    assert "classifier" in run.diagnosis.evidence


def test_agent_skips_measurement_when_not_asked(registry):
    agent = DiagnosisAgent(registry)
    run = agent.run(
        "Is there a nodule here?",
        context={"image": make_nodule_image(seed=8), "mask": make_mask()},
    )
    # No size language in the query, so the measurement tool is not called even
    # though a mask is available.
    assert run.tool_sequence() == ["image_classifier"]


def test_agent_loops_until_a_decision_and_returns_structured_diagnosis(registry):
    agent = DiagnosisAgent(registry)
    run = agent.run(
        "Measure the lesion size.",
        context={"image": make_nodule_image(seed=2), "mask": make_mask(radius=7)},
    )
    d = run.diagnosis
    # Structured output contract.
    assert isinstance(d, Diagnosis)
    payload = d.as_dict()
    for key in ("label", "confidence", "rationale", "evidence", "steps"):
        assert key in payload
    assert isinstance(payload["label"], str)
    assert 0.0 <= payload["confidence"] <= 1.0
    assert payload["steps"] == len(run.observations)
    # The loop terminated on its own, well within budget.
    assert payload["steps"] <= agent.max_steps


def test_agent_does_not_repeat_a_tool(registry):
    agent = DiagnosisAgent(registry)
    run = agent.run(
        "How large is the lesion area?",
        context={"image": make_nodule_image(seed=4), "mask": make_mask(radius=5)},
    )
    seq = run.tool_sequence()
    assert len(seq) == len(set(seq)), "each tool should run at most once"


def test_agent_handles_missing_image_gracefully(registry):
    agent = DiagnosisAgent(registry)
    run = agent.run("What is the diagnosis?", context={})
    # No image means no classifier call, but the loop still terminates with a
    # structured, if indeterminate, answer.
    assert run.tool_sequence() == []
    assert run.diagnosis.label == "indeterminate"
    assert run.diagnosis.confidence == 0.0


def test_clear_image_yields_clear_label(registry):
    agent = DiagnosisAgent(registry)
    run = agent.run(
        "Any finding?",
        context={"image": make_clear_image(seed=11)},
    )
    assert run.diagnosis.label == "clear"


def test_scripted_planner_drives_an_exact_sequence(registry):
    # The loop must honour whatever the pluggable backend returns. Drive it
    # through measure then classify, the reverse of the rule based order.
    fallback = Diagnosis(label="x", confidence=0.0, rationale="fallback")
    decisions = [
        PlannerDecision(call=ToolCall("measure_lesion", {"mask": make_mask()})),
        PlannerDecision(
            call=ToolCall("image_classifier", {"image": make_nodule_image()})
        ),
        PlannerDecision(
            final=Diagnosis(label="nodule", confidence=0.9, rationale="scripted")
        ),
    ]
    planner = ScriptedPlanner(decisions, fallback)
    agent = DiagnosisAgent(registry, planner=planner)
    run = agent.run("ignored", context={})
    assert run.tool_sequence() == ["measure_lesion", "image_classifier"]
    assert run.diagnosis.label == "nodule"
    assert run.diagnosis.steps == 2


def test_step_budget_is_enforced(registry):
    # A planner that always asks to classify would loop forever without a
    # budget. The agent must stop and still return a diagnosis.
    class NeverDecides:
        def plan(self, query, tool_names, observations, context):
            return PlannerDecision(
                call=ToolCall("image_classifier", {"image": make_nodule_image()})
            )

    agent = DiagnosisAgent(registry, planner=NeverDecides(), max_steps=3)
    run = agent.run("loop please", context={})
    assert len(run.observations) == 3
    assert isinstance(run.diagnosis, Diagnosis)
    assert run.diagnosis.label == "nodule"


def test_planner_chooses_measurement_only_with_a_mask():
    # Without a mask in context the rule based planner must not request the
    # measurement tool even for a size question.
    reg = ToolRegistry()
    from src.tools import MeasurementTool

    reg.register(MeasurementTool())
    planner = RuleBasedPlanner()
    decision = planner.plan(
        "what is the size of the lesion",
        reg.names(),
        observations=[],
        context={},
    )
    assert decision.is_final()


def test_max_steps_validation(registry):
    with pytest.raises(ValueError):
        DiagnosisAgent(registry, max_steps=0)
