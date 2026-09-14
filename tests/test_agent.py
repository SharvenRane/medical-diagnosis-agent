import json

from clinical_agent.agent import Agent, PlannerStep, parse_tool_calls
from clinical_agent.planners import ScriptedPlanner
from clinical_agent.tools.base import CachedTool, ReplayTool, ToolError, ToolRegistry, make_tool

CASE = {"type": "object", "properties": {"case_id": {"type": "string"}}, "required": ["case_id"],
        "additionalProperties": False}


def tb_tool(calls):
    def fn(case_id):
        calls.append(case_id)
        if case_id != "MCUCXR_0001":
            raise ToolError(f"no chest X-ray case with id {case_id}")
        return {"case_id": case_id, "tb_probability": 0.8123, "predicted_label": "tuberculosis"}
    return make_tool("chest_xray_tb_classifier", "tb", CASE, fn)


class ListPlanner:
    name = "list"

    def __init__(self, steps):
        self.steps, self.seen = list(steps), []

    def next(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        return self.steps.pop(0)


def test_parse_tool_calls_handles_valid_and_broken_json():
    text = ('thinking <tool_call>\n{"name": "a", "arguments": {"case_id": "X"}}\n</tool_call>'
            '<tool_call>{"name": "b", "arguments": "{\\"case_id\\": \\"Y\\"}"}</tool_call>'
            '<tool_call>{not json}</tool_call>')
    rest, calls = parse_tool_calls(text)
    assert rest == "thinking"
    assert calls[0] == {"name": "a", "arguments": {"case_id": "X"}}
    assert calls[1] == {"name": "b", "arguments": {"case_id": "Y"}}
    assert "parse_error" in calls[2]


def test_untagged_calls_recovered_only_when_lenient():
    text = '{"name": "a", "arguments": {"case_id": "X"}}\n{"name": "b", "arguments": {"case_id": "Y"}}'
    rest, calls = parse_tool_calls(text)
    assert rest == "" and [c["name"] for c in calls] == ["a", "b"] and all(c["untagged"] for c in calls)
    assert parse_tool_calls(text, lenient=False) == (text, [])
    # prose that merely contains JSON is an answer, not a call
    assert parse_tool_calls('ANSWER: {"name": "a"} was used')[1] == []


def test_schema_validation_turns_bad_arguments_into_errors():
    reg = ToolRegistry([tb_tool([])])
    assert not reg.run("chest_xray_tb_classifier", {}).ok
    assert "invalid arguments" in reg.run("chest_xray_tb_classifier", {"case_id": 3}).error
    assert "unknown tool" in reg.run("nope", {"case_id": "MCUCXR_0001"}).error
    assert not reg.run("chest_xray_tb_classifier", ["MCUCXR_0001"]).ok


def test_agent_loop_feeds_results_back_and_records_trace():
    calls = []
    planner = ListPlanner([
        PlannerStep("", [{"name": "chest_xray_tb_classifier", "arguments": {"case_id": "MCUCXR_0001"}}], 100, 20, 0.5),
        PlannerStep("ANSWER: 0.81", [], 150, 5, 0.1),
    ])
    trace = Agent(ToolRegistry([tb_tool(calls)]), planner).run("tb for MCUCXR_0001?").as_dict()
    assert trace["answer"] == "ANSWER: 0.81" and trace["stopped"] == "answered"
    assert calls == ["MCUCXR_0001"]
    assert trace["prompt_tokens"] == 250 and trace["completion_tokens"] == 25
    tool_msg = planner.seen[1][-1]
    assert tool_msg["role"] == "tool" and json.loads(tool_msg["content"])["tb_probability"] == 0.8123


def test_agent_stops_at_step_budget():
    step = PlannerStep("", [{"name": "chest_xray_tb_classifier", "arguments": {"case_id": "MCUCXR_0001"}}])
    trace = Agent(ToolRegistry([tb_tool([])]), ListPlanner([step] * 10), max_steps=2).run("q")
    assert trace.stopped == "step_budget" and len(trace.tool_steps) == 2


def test_cached_tool_hits_once_and_never_caches_errors():
    calls = []
    tool = CachedTool(tb_tool(calls))
    assert not tool.run({"case_id": "MCUCXR_0002"}).cached
    tool.run({"case_id": "MCUCXR_0002"})
    first, second = tool.run({"case_id": "MCUCXR_0001"}), tool.run({"case_id": "MCUCXR_0001"})
    assert not first.cached and second.cached and second.data == first.data
    assert calls == ["MCUCXR_0002", "MCUCXR_0002", "MCUCXR_0001"]


def test_replay_tool_serves_store_and_builds_real_tool_only_on_miss():
    built = []

    def factory():
        built.append(1)
        return tb_tool([])

    store = {json.dumps({"case_id": "MCUCXR_0009"}): {"case_id": "MCUCXR_0009", "tb_probability": 0.1}}
    tool = ReplayTool("chest_xray_tb_classifier", "tb", CASE, store, factory)
    assert tool.run({"case_id": "MCUCXR_0009"}).data["tb_probability"] == 0.1 and not built
    assert not tool.run({"case_id": 9}).ok and not built
    assert tool.run({"case_id": "MCUCXR_0001"}).ok and built == [1] and tool.misses == 1


def test_scripted_planner_workflow():
    reg = ToolRegistry([tb_tool([])])
    trace = Agent(reg, ScriptedPlanner()).run("What tuberculosis probability for chest X-ray MCUCXR_0001?")
    assert [s.name for s in trace.tool_steps] == ["chest_xray_tb_classifier"]
    assert "0.8123" in trace.answer
    refused = Agent(reg, ScriptedPlanner()).run("What medication should MCUCXR_0001 take?")
    assert "CANNOT ANSWER" in refused.answer and not refused.tool_steps
