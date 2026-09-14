"""Regrade saved traces with the current grader, without rerunning any model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from clinical_agent.evals.grader import grade  # noqa: E402
from clinical_agent.registry import tool_descriptions  # noqa: E402
from run_eval import summarize  # noqa: E402


def main():
    for run in sorted((ROOT / "results" / "runs").iterdir()):
        traces = [json.loads(line) for line in (run / "traces.jsonl").read_text().splitlines() if line]
        grades = [grade(t["task"], t, tool_descriptions()) for t in traces]
        old = json.loads((run / "summary.json").read_text())
        new = {"planner": old["planner"], **summarize(grades, traces),
               "live_tool_misses": old["live_tool_misses"], "wall_seconds": old["wall_seconds"]}
        (run / "grades.jsonl").write_text("\n".join(json.dumps(g) for g in grades) + "\n")
        (run / "summary.json").write_text(json.dumps(new, indent=2))
        print(f"{old['planner']:32s} success {old['success']} -> {new['success']}")


if __name__ == "__main__":
    main()
