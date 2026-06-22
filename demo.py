"""A small end to end demo of the diagnosis agent on synthetic inputs.

Run it directly:

    python demo.py

It calibrates the tiny classifier, builds a registry, and runs two queries: a
plain label question and a size question. Nothing is downloaded and no API key
is needed.
"""

from __future__ import annotations

import json

from src.agent import DiagnosisAgent
from src.synthetic import build_calibration_set, make_mask, make_nodule_image
from src.tools import ImageClassifierTool, MeasurementTool, ToolRegistry


def build_agent() -> DiagnosisAgent:
    samples, targets, labels = build_calibration_set()
    clf = ImageClassifierTool(labels=labels, seed=7)
    clf.calibrate(samples, targets)
    registry = ToolRegistry()
    registry.register(clf)
    registry.register(MeasurementTool())
    return DiagnosisAgent(registry)


def main() -> None:
    agent = build_agent()
    image = make_nodule_image(seed=99)
    mask = make_mask(radius=6)

    print("Query 1: plain label question")
    run = agent.run("What is this lesion?", context={"image": image})
    print(json.dumps(run.as_dict(), indent=2))
    print()

    print("Query 2: size question")
    run = agent.run(
        "How big is the lesion and what is its diameter?",
        context={"image": image, "mask": mask},
    )
    print(json.dumps(run.as_dict(), indent=2))


if __name__ == "__main__":
    main()
