"""Run one planner over every task and write per task traces, grades and a summary."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_agent.agent import Agent  # noqa: E402
from clinical_agent.evals.grader import grade  # noqa: E402
from clinical_agent.evals.tasks import build_tasks  # noqa: E402
from clinical_agent.planners import HFToolPlanner, ScriptedPlanner  # noqa: E402
from clinical_agent.registry import build_replay_registry, tool_descriptions  # noqa: E402


def load_oracle(cache: dict) -> dict:
    return {tool: {json.loads(k)["case_id"]: v for k, v in rows.items()} for tool, rows in cache.items()}


def summarize(grades: list[dict], traces: list[dict]) -> dict:
    answerable = [g for g in grades if not g["category"].startswith("abstain")]
    abstain = [g for g in grades if g["category"].startswith("abstain")]
    by_cat = defaultdict(list)
    for g in grades:
        by_cat[g["category"]].append(g["success"])
    recalls = [g["required_recall"] for g in answerable if g["required_recall"] is not None]
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    return {
        "tasks": len(grades),
        "success": mean([g["success"] for g in grades]),
        "answerable_success": mean([g["success"] for g in answerable]),
        "abstention_success": mean([g["success"] for g in abstain]),
        "paraphrase_success": mean([g["success"] for g in grades if g["category"].startswith("paraphrase")]),
        "false_abstention": mean([g["abstained"] for g in answerable]),
        "required_tool_recall": mean(recalls),
        "tool_calls_per_task": mean([len(t["tool_calls"]) for t in traces]),
        "extra_calls_per_task": mean([g["extra_calls"] for g in grades]),
        "malformed_call_rate": round(sum(g["invalid_calls"] for g in grades) / max(1, sum(len(t["tool_calls"]) for t in traces)), 3),
        "tasks_with_format_errors": mean([g["format_errors"] > 0 for g in grades]),
        "tasks_with_unsupported_numbers": mean([bool(g["unsupported_numbers"]) for g in grades]),
        "step_budget_hits": sum(g["stopped"] == "step_budget" for g in grades),
        "median_llm_seconds": round(statistics.median(t["llm_seconds"] for t in traces), 3),
        "p90_llm_seconds": round(sorted(t["llm_seconds"] for t in traces)[int(0.9 * (len(traces) - 1))], 3),
        "mean_prompt_tokens": round(statistics.mean(t["prompt_tokens"] for t in traces)),
        "mean_completion_tokens": round(statistics.mean(t["completion_tokens"] for t in traces)),
        "by_category": {c: mean(v) for c, v in sorted(by_cat.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", required=True, help="'scripted' or a Hugging Face model id")
    ap.add_argument("--cache", default=str(ROOT / "results" / "tool_cache.json"))
    ap.add_argument("--truth", default=str(ROOT / "results" / "ground_truth.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--strict-format", action="store_true", help="do not recover tool calls written without tags")
    args = ap.parse_args()

    cache = json.loads(Path(args.cache).read_text())
    truth = json.loads(Path(args.truth).read_text())
    tasks = build_tasks(load_oracle(cache), truth["cxr_ids"], truth["ct_ids"])
    if args.limit:
        tasks = tasks[:: max(1, len(tasks) // args.limit)][: args.limit]
    registry, replay = build_replay_registry(args.cache)
    planner = ScriptedPlanner() if args.planner == "scripted" else HFToolPlanner(args.planner, lenient_parse=not args.strict_format)
    agent = Agent(registry, planner, max_steps=args.max_steps)

    out = Path(args.out) / planner.name
    out.mkdir(parents=True, exist_ok=True)
    traces, grades = [], []
    t0 = time.time()
    for i, task in enumerate(tasks):
        trace = agent.run(task.question).as_dict()
        g = grade(task.as_dict(), trace, tool_descriptions())
        traces.append({"task": task.as_dict(), **trace})
        grades.append(g)
        mark = "ok " if g["success"] else "BAD"
        print(f"[{i + 1}/{len(tasks)}] {mark} {task.id:26s} calls={len(trace['tool_calls'])} {g['answer'][:90]!r}", flush=True)

    summary = {"planner": planner.name, **summarize(grades, traces),
               "live_tool_misses": {n: t.misses for n, t in replay.items()}, "wall_seconds": round(time.time() - t0)}
    (out / "traces.jsonl").write_text("\n".join(json.dumps(t) for t in traces) + "\n")
    (out / "grades.jsonl").write_text("\n".join(json.dumps(g) for g in grades) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
