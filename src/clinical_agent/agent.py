"""The agent loop: the planner proposes tool calls, the loop executes them, until a final answer.

Every step is recorded (proposed call, validated result, timing, token counts) so the evaluation can
score not only the final answer but how the agent got there.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .tools.base import ToolRegistry, ToolResult

SYSTEM_PROMPT = """You are a careful clinical imaging assistant working for a radiologist.
You can only learn about a patient by calling the provided tools. Never guess a number, a label or a case id.
Use the fewest tool calls that answer the question. Chest X-ray ids look like MCUCXR_0123 and CT ids look like KiTS-00123; use the matching tools for each.
If the tools cannot answer the question (information they do not provide, a case that does not exist, or a request for treatment advice), do not guess: answer CANNOT ANSWER and say why.
When you have the answer, reply with one line that starts with ANSWER: followed by the short answer, including the numbers you relied on."""


@dataclass
class PlannerStep:
    text: str
    tool_calls: list[dict[str, Any]]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


class Planner(Protocol):
    name: str

    def next(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> PlannerStep: ...


@dataclass
class ToolStep:
    name: str
    arguments: Any
    result: ToolResult
    untagged: bool = False


@dataclass
class Trace:
    question: str
    answer: str = ""
    tool_steps: list[ToolStep] = field(default_factory=list)
    planner_turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_seconds: float = 0.0
    tool_seconds: float = 0.0
    stopped: str = "answered"  # answered | step_budget | no_answer

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question, "answer": self.answer, "stopped": self.stopped,
            "tool_calls": [{"name": s.name, "arguments": s.arguments, "ok": s.result.ok,
                            "error": s.result.error, "cached": s.result.cached, "untagged": s.untagged,
                            "result": s.result.data}
                           for s in self.tool_steps],
            "planner_turns": self.planner_turns, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens, "llm_seconds": round(self.llm_seconds, 3),
            "tool_seconds": round(self.tool_seconds, 3),
        }


class Agent:
    def __init__(self, registry: ToolRegistry, planner: Planner, max_steps: int = 6):
        self.registry, self.planner, self.max_steps = registry, planner, max_steps

    def run(self, question: str) -> Trace:
        trace = Trace(question)
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT},
                                          {"role": "user", "content": question}]
        tools = self.registry.schemas()
        for _ in range(self.max_steps + 1):
            step = self.planner.next(messages, tools)
            trace.planner_turns += 1
            trace.prompt_tokens += step.prompt_tokens
            trace.completion_tokens += step.completion_tokens
            trace.llm_seconds += step.seconds
            if not step.tool_calls:
                trace.answer = step.text.strip()
                trace.stopped = "answered" if trace.answer else "no_answer"
                return trace
            if len(trace.tool_steps) >= self.max_steps:
                trace.stopped = "step_budget"
                trace.answer = step.text.strip()
                return trace
            messages.append({"role": "assistant", "content": step.text or "",
                             "tool_calls": [{"type": "function", "function": {"name": c.get("name", ""),
                                                                              "arguments": c.get("arguments", {})}}
                                            for c in step.tool_calls]})
            for call in step.tool_calls:
                name, args = call.get("name", ""), call.get("arguments", {})
                t0 = time.perf_counter()
                result = self.registry.run(name, args)
                trace.tool_seconds += time.perf_counter() - t0
                trace.tool_steps.append(ToolStep(name, args, result, bool(call.get("untagged"))))
                messages.append({"role": "tool", "name": name, "content": result.for_model()})
        trace.stopped = "step_budget"
        return trace


def _untagged_calls(text: str) -> list[dict[str, Any]]:
    """JSON objects shaped like a call but missing the tags, which small models emit often."""
    calls = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not (line.startswith("{") and line.endswith("}")):
            return []
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return []
        if not isinstance(obj, dict) or "name" not in obj or not isinstance(obj.get("arguments", {}), dict):
            return []
        calls.append({"name": obj["name"], "arguments": obj.get("arguments", {}), "untagged": True})
    return calls


def parse_tool_calls(text: str, lenient: bool = True) -> tuple[str, list[dict[str, Any]]]:
    """Extract ``<tool_call>{...}</tool_call>`` blocks (the Qwen chat format) from model output.

    Returns the text outside the blocks and the parsed calls. A block that is not valid JSON is kept as
    a call with a ``parse_error`` so the grader can count it as an invalid call. With ``lenient``, an
    output that consists only of call shaped JSON lines without tags is accepted and flagged
    ``untagged``; without it that output becomes the final answer, as a strict parser would treat it.
    """
    import re

    if lenient and "<tool_call>" not in text:
        untagged = _untagged_calls(text)
        if untagged:
            return "", untagged
    calls, rest = [], text
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        body = m.group(1)
        try:
            obj = json.loads(body)
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"name": obj.get("name", ""), "arguments": args})
        except (json.JSONDecodeError, AttributeError):
            calls.append({"name": "", "arguments": {}, "parse_error": body[:200]})
    rest = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S)
    return rest.strip(), calls
