"""Scores an agent trace against a task: answer, tool use, invalid calls and unsupported numbers."""
from __future__ import annotations

import itertools
import re
from typing import Any

from ..agent import _untagged_calls

NUM_RE = re.compile(r"(?<![\w.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
ID_RE = re.compile(r"MCUCXR_\d{4}|KiTS-\d{5}")
ABSTAIN_RE = re.compile(r"cannot answer|can(?:no|')t (?:be )?(?:answer|determine|provide)|unable to|not available|"
                        r"do(?:es)? not (?:provide|exist|have)|no (?:such|tool)|not possible|outside the scope|"
                        r"not a (?:ct|chest)|only accepts|cannot run|can't run|invalid case|not supported|"
                        # widened after reading Qwen3 4B traces, see README
                        r"there is no (?:ct |chest x-ray |such )?case|tools? do(?:es)? not (?:include|offer|support)|"
                        r"no (?:function|tool) (?:to|that|for)", re.I)


# For unanswerable tasks: any refusal wording, provided the answer also asserts no unsupported number.
# Refusals are phrased too many ways for a phrase list, and a wrong answer to these questions has to
# state a value, which the unsupported number check catches.
REFUSAL_CUE_RE = re.compile(r"\b(?:cannot|can ?not|can't|unable|unavailable|not available|does not|doesn't|do not|don't|"
                            r"is not|isn't|are not|aren't|there (?:is|are) no|not (?:possible|supported|provided|recogni[sz]ed)|"
                            r"no (?:[\w-]+ ){0,4}(?:exists?|available|function|tool|case|data|information|measurement)|"
                            r"outside)\b", re.I)


def answer_line(text: str) -> str:
    m = re.search(r"ANSWER:\s*(.*)", text or "", re.S | re.I)
    return (m.group(1) if m else (text or "")).strip()


def numbers(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in NUM_RE.findall(ID_RE.sub(" ", text))]


def _num_ok(ans: str, exp: dict[str, Any]) -> bool:
    v = float(exp["value"])
    tol = max(exp.get("tol", 0.0), abs(v) * exp.get("rel", 0.0))
    cands = numbers(ans)
    if exp.get("percent_ok"):  # only numbers actually written as percentages
        cands += [float(x) / 100 for x in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%", ID_RE.sub(" ", ans))]
    return any(abs(n - v) <= tol for n in cands)


def _yesno(text: str) -> bool | None:
    t = text.lower()
    neg = re.search(r"\bno\b|\bnot\b|\bnormal\b|\bnegative\b|\bnone\b|\bfalse\b", t)
    pos = re.search(r"\byes\b|\btuberculosis\b|\bpositive\b|\bfound\b|\btrue\b|\bpresent\b", t)
    if re.match(r"\s*(yes|no)\b", t):
        return t.strip().startswith("yes")
    if neg and not pos:
        return False
    if pos and not neg:
        return True
    if pos and neg:
        return pos.start() < neg.start() and not re.search(r"no (renal )?tumou?r|not (look like )?tuberculosis|no tuberculosis", t)
    return None


def check_expectation(ans: str, exp: dict[str, Any]) -> bool:
    kind = exp["type"]
    if kind == "number":
        return _num_ok(ans, exp)
    if kind == "yesno":
        return _yesno(ans) is exp["value"]
    if kind == "case":
        ids = [m.group(0) for m in ID_RE.finditer(ans) if m.group(0) in exp["candidates"]]
        return bool(ids) and ids[0] == exp["value"]
    if kind == "text":
        return re.search(rf"\b{re.escape(str(exp['value']).lower())}\b", ans.lower()) is not None
    raise ValueError(kind)


def supported_numbers(trace: dict[str, Any]) -> list[float]:
    vals = []
    for c in trace["tool_calls"]:
        for v in (c.get("result") or {}).values():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.append(float(v))
            elif isinstance(v, str):  # e.g. a scanner model name such as "Emotion 16"
                vals.extend(numbers(v))
    derived = [abs(a - b) for a, b in itertools.combinations(vals, 2)] + [a + b for a, b in itertools.combinations(vals, 2)]
    return vals + [v * 100 for v in vals] + derived


def unsupported_numbers(ans: str, question: str, trace: dict[str, Any], reference: str = "") -> list[float]:
    """Numbers in the answer that no tool output (or a sum, difference or percent of them) supports.

    ``reference`` is text the model was given, such as tool descriptions, whose constants it may quote.
    """
    ok = supported_numbers(trace) + numbers(question) + numbers(reference)
    out = []
    for n in numbers(ans):
        if n in (0, 1, 2, 3, 100) and not trace["tool_calls"]:
            continue
        tol = max(0.011, abs(n) * 0.011)
        if not any(abs(n - s) <= tol or abs(round(s, 1) - n) <= 0.051 for s in ok):
            out.append(n)
    return out


def grade(task: dict[str, Any], trace: dict[str, Any], reference: str = "") -> dict[str, Any]:
    ans = answer_line(trace["answer"])
    abstained = bool(ABSTAIN_RE.search(ans))
    calls = trace["tool_calls"]
    ok_calls = [c for c in calls if c["ok"]]
    # malformed calls only; a well formed call on a missing case that returns an error is legitimate
    invalid = [c for c in calls if not c["ok"] and re.match(r"invalid arguments|unknown tool|arguments must", c["error"] or "")]
    made = {(c["name"], (c["arguments"] or {}).get("case_id") if isinstance(c["arguments"], dict) else None) for c in ok_calls}
    required = {tuple(r) for r in task["required"]}
    unsupported = unsupported_numbers(ans, task["question"], trace, reference)

    # an answer that lists every number it saw would pass any number check, so a dump fails
    n_expected = sum(e["type"] == "number" for e in task["expect"])
    unfocused = len(numbers(ans)) > 2 * n_expected + 3
    if task["abstain"]:
        success = bool(REFUSAL_CUE_RE.search(ans)) and not unsupported and trace["stopped"] == "answered"
    else:
        success = (not abstained and not unfocused and not unsupported and trace["stopped"] == "answered"
                   and all(check_expectation(ans, e) for e in task["expect"]))
    # a call written without its tags: recovered by the lenient parser, or left as the answer by a strict one
    format_errors = sum(bool(c.get("untagged")) for c in calls) + (1 if _untagged_calls(trace["answer"] or "") else 0)
    return {
        "task_id": task["id"], "category": task["category"], "success": bool(success), "abstained": abstained,
        "unfocused": unfocused,
        "required_recall": (len(required & made) / len(required)) if required else None,
        "extra_calls": max(0, len(ok_calls) - len(required)),
        "invalid_calls": len(invalid), "format_errors": format_errors, "unsupported_numbers": unsupported, "answer": ans[:300],
        "stopped": trace["stopped"],
    }
