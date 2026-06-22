# medical-diagnosis-agent

A small but real agent that diagnoses synthetic medical image patches by
reasoning over a sequence of tool calls. The agent plans a step, calls a tool,
observes the result, then decides whether it has enough evidence or needs
another tool. When it is satisfied it returns a structured diagnosis.

The whole thing runs on CPU with no API key and no model downloads. The
language model that drives planning is pluggable, and the default backend is a
deterministic rule based stub, so the agent is fully testable offline.

## What is in the box

Two real tools the agent can reach for:

* **Image classifier.** A tiny convolutional network in PyTorch that maps a
  grayscale patch to a label with per class probabilities. It carries no
  pretrained weights. Instead it calibrates in a fraction of a second on a
  handful of synthetic prototypes, which is enough to separate the two classes
  used here. The forward pass and the decision rule are genuine.
* **Measurement tool.** A connected component analysis over a binary lesion
  mask. It finds the largest region and reports area, bounding box, longest
  axis, and equivalent circular diameter. These are deterministic geometric
  facts, the kind of quantitative read you would want next to a label.

The agent loop and the planner interface tie them together.

## How the loop works

On every iteration the agent asks its planner a single question: given the
query, the tools that exist, and the transcript so far, what should happen next?
The planner answers with either one more tool call or a final diagnosis. The
loop runs the requested tool, appends the observation, and asks again. A step
budget guards against a planner that never commits.

The default `RuleBasedPlanner` follows a transparent policy. It runs the image
classifier first, because the label is the spine of any diagnosis. If the query
talks about size or extent and a mask is available, it then runs the
measurement tool. Otherwise it commits. When both reads are present and the
lesion is large, it nudges confidence upward because two independent signals
agree.

## Pluggable planning

The loop never imports a concrete language model client. It talks to whatever
object satisfies the `Planner` protocol, which is a single `plan` method. That
makes the rule based stub and a future real language model interchangeable. The
repo also ships a `ScriptedPlanner` that replays a fixed list of decisions,
which is handy for tests and for showing that the loop honours whatever a
backend returns.

## Structured output

A run returns the tool sequence, the planner thoughts, and a `Diagnosis` with a
label, a confidence in the zero to one range, a plain language rationale, an
evidence bundle holding the raw tool outputs, and the number of steps taken.

## Layout

```
src/
  types.py       data structures: ToolCall, ToolResult, Diagnosis, PlannerDecision
  tools.py       ImageClassifierTool, MeasurementTool, ToolRegistry
  llm.py         Planner protocol, RuleBasedPlanner, ScriptedPlanner
  agent.py       DiagnosisAgent: the plan, call, observe, decide loop
  synthetic.py   deterministic image and mask generators
tests/           pytest behaviour tests
demo.py          end to end run on synthetic inputs
```

## Running it

Install the dependencies:

```
pip install -r requirements.txt
```

Run the demo:

```
python demo.py
```

Run the tests:

```
python -m pytest tests/ -q
```

The suite is twenty behaviour checks. They confirm that the classifier
separates the two synthetic classes, that the measurement tool reports correct
geometry and picks the largest component, that the agent calls the right tool
for a given query, that it loops until it reaches a decision without repeating a
tool, that it honours a scripted backend and a step budget, and that the final
answer is a well formed structured diagnosis.

## A note on scope

The classifier and the synthetic patches are intentionally toy. The goal of
this repo is a correct agent architecture: a real tool calling loop, a clean
planner boundary, and honest structured output. None of the numbers here are
clinical, and no benchmark figures are claimed beyond what a run on the
synthetic data actually produces.
