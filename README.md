# medical-diagnosis-agent

A local language model agent that answers radiology questions by calling real imaging models as tools, and an evaluation harness that scores how it gets there, not only what it says.

The tools are trained models from my other repositories: a 3D MONAI SegResNet that segments kidneys and renal tumors on CT ([kidney-tumor-ct-segmentation](https://github.com/SharvenRane/kidney-tumor-ct-segmentation)) and a ResNet50 tuberculosis classifier on chest X-rays ([tensorrt-optimization](https://github.com/SharvenRane/tensorrt-optimization)). The agent runs open weights Qwen models on one local GPU with their native tool calling format. Every question is asked about held out cases neither imaging model saw in training.

## Results

121 tasks per planner, RTX 5070 Ti 16 GB, greedy decoding, bfloat16. Full tables in [`results/RESULTS.md`](results/RESULTS.md).

| planner | success | answerable | refusals | paraphrases | untagged calls | unsupported numbers | planner s per task |
|---|---|---|---|---|---|---|---|
| scripted-workflow | 96.7% | 96.0% | 100.0% | 66.7% | 0.0% | 0.0% | 0.00 |
| Qwen2.5-1.5B-Instruct-strict | 67.8% | 69.3% | 60.0% | 58.3% | 14.0% | 5.8% | 1.02 |
| Qwen2.5-1.5B-Instruct | 69.4% | 71.3% | 60.0% | 66.7% | 14.0% | 5.8% | 1.17 |
| Qwen2.5-3B-Instruct | 91.7% | 91.1% | 95.0% | 91.7% | 0.0% | 0.8% | 2.20 |
| Qwen3-4B-Instruct-2507 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 2.95 |

"Refusals" is the 20 unanswerable tasks. "Untagged calls" and "unsupported numbers" are shares of tasks. The strict row counts a tool call written without its tags as the final answer; the other Qwen rows recover such calls, and for 3B and 4B the two modes score identically.

**The scripted workflow is the baseline to beat.** It is the regex plus if statement pipeline a team writes first. On the exact question templates it was written for it is perfect and free. On 12 paraphrased questions it gets 8 right, and one miss is a silent wrong answer: asked "Is KiTS-00182 tumor free?" it answers "yes" because it found a tumor and matched the keyword. Asked which of two CTs has the bigger tumor, it lists both volumes without choosing.

**Qwen3 4B Instruct 2507 matches the script where the script works and keeps working where it breaks.** It answered all 101 answerable tasks, including every paraphrase and every comparison that needs arithmetic over two tool results, declined all 20 unanswerable ones, and never wrote a number the tools did not return. It costs about 3 seconds of planning per question, and caching the segmentation outputs keeps tool time out of that figure.

**Qwen2.5 1.5B Instruct fails in the ways that matter clinically.** The failures cluster in multi step tasks:

* On 13 of 14 questions that need two different tools it called one tool and answered anyway. In 8 of those it reported the chest X-ray TB probability as 0.86, which is the classifier's accuracy copied from the tool description, not a result for that patient.
* Asked for a CT's scanner and tumor extent, it called only the segmentation tool and stated the scanner was "GE Healthcare". The study was acquired on a Siemens scanner.
* It picked the right CT in comparisons but subtracted wrong (396.8 minus 122.6 reported as 43.2 mL).
* Asked for a liver volume or the radiologist's report, it ran a tool and returned whatever numbers came back instead of declining.
* 14% of tasks contain a tool call written as bare JSON without the `<tool_call>` tags its own chat template asks for. A strict parser treats that as a final answer (67.8% success); recovering those calls (69.4%) helps less than you might expect because the model's next step is often wrong anyway.

**Qwen2.5 3B Instruct sits in between, and its errors are different in kind.** It always calls the right tools (100% required tool recall) and refuses correctly, but:

* In 5 comparison answers it writes a corrupted case id at the start of its final answer ("ATICHEALTHCXR_0383", "ANNELINE", "ANK-00013"), so a downstream system could not tell which study it meant. The raw generated text contains these strings.
* In 3 CT comparisons it names the larger tumor in its reasoning and does the subtraction right, then writes only the difference on the ANSWER line. The grader reads the ANSWER line, which the system prompt defines as the output, so these fail.
* It makes 41 redundant tool calls across the suite, repeating calls it already has results for, and once loops until the 6 step budget runs out.

**The tools are the ceiling.** A perfect agent is still only as right as the models it calls. On the same held out cases:

| tool | measured against clinical ground truth |
|---|---|
| TB classifier, 42 X-rays | accuracy 0.857, sensitivity 0.722, specificity 0.958 |
| kidney and tumor segmentation, 32 CTs | tumor found in 32 of 32 cases that have one; median absolute tumor volume error 5.8 mL (17.9% relative); median kidney volume error 8.3 mL |

The worst segmentation case, KiTS-00037, reports 430.7 mL of tumor where the label has 5.9 mL. An agent will repeat that number faithfully, which is why the tool descriptions state each model's validated accuracy and say it is not a diagnostic device.

## How it works

```
question ──► planner (LLM) ──► tool call JSON ──► schema validation ──► tool ──► result JSON
                 ▲                                                                 │
                 └───────────────────────── appended as a tool message ◄──────────┘
                 repeats until the planner writes "ANSWER: ..." or the step budget runs out
```

* **Tools** declare a name, a description and a JSON schema. That schema is what the model sees and also what `jsonschema` validates every call against before any work happens, so a malformed call comes back to the model as a structured error instead of an exception.
* **Case ids do not leak labels.** Montgomery files are named `MCUCXR_0338_1.png` where the suffix is the diagnosis; tools take `MCUCXR_0338`.
* **Planners** implement one method, `next(messages, tools)`. `HFToolPlanner` renders the conversation with the model's own chat template (`tools=` argument) and parses `<tool_call>` blocks. `ScriptedPlanner` is the baseline.
* **Every step is traced**: proposed calls, arguments, results, errors, whether a call was cached, whether its tags were missing, prompt and completion tokens, planner seconds.

| tool | backed by | returns |
|---|---|---|
| `chest_xray_tb_classifier` | ResNet50 exported to ONNX, ONNX Runtime | TB probability, label at 0.5 |
| `chest_xray_lung_fields` | Montgomery manual lung masks | left and right lung area, ratio, lung fraction |
| `chest_xray_patient_demographics` | Montgomery clinical readings | sex, age |
| `ct_kidney_tumor_segmentation` | MONAI SegResNet, 1.5 mm grid, sliding window 96³ | kidney and tumor volume (mL), tumor found, regions, largest extent (mm) |
| `ct_study_info` | C4KC-KiTS DICOM metadata | sex, age, scanner manufacturer and model |

## Evaluation design

**Held out cases only.** The 42 chest X-rays are the classifier's test split and the 32 CTs are the segmentation model's test split (seed 42, 15%).

**Expected answers come from the tools, not from ground truth.** `scripts/warm_cache.py` runs every tool once on every case and saves the outputs. A task's expected answer is what correct use of those outputs gives, so the task score measures the agent, and `scripts/tool_accuracy.py` measures the tools separately. The saved outputs also let a language model be evaluated without sharing the GPU with a 3D segmentation network; a call on anything not in the store builds the real tool and runs it live.

**Task families** (`src/clinical_agent/evals/tasks.py`, deterministic from a seed):

| family | tasks | what it checks |
|---|---|---|
| single tool lookups (TB probability, TB yes or no, lung ratio, tumor volume, kidney volume, tumor present) | 59 | the right tool on the right case, reported exactly |
| two different tools on one case | 14 | planning more than one call |
| compare three X-rays, compare two CTs with the difference in mL | 16 | several calls plus reasoning over results |
| paraphrases of the above | 12 | wording the templates never use, written before any planner saw them |
| unknown case ids, wrong modality, out of scope, information no tool provides | 20 | declining instead of guessing |

**Metrics** (`src/clinical_agent/evals/grader.py`):

* task success: every expected value present within tolerance (a probability may be written as a percentage), no refusal, no unsupported number, run finished
* an answer that lists more than twice as many numbers as asked for, plus three, fails as unfocused, since a dump of every tool field would otherwise pass any number check
* required tool recall: share of the necessary (tool, case) calls actually made
* unsupported numbers: any number in the answer supported by none of the tool outputs (or a sum, difference or percent of two of them), the question or the tool descriptions
* format errors: tool calls written without their tags
* malformed calls: schema failures and unknown tools; a well formed call on a missing case that returns an error is correct behaviour and not counted
* planner seconds and tokens per task

**Changes made to the grader after seeing results**, all rescored from saved traces with `scripts/rescore.py`:

1. The first scripted run passed number checks by dumping all tool JSON, so the unfocused rule was added and the baseline given real answer templates.
2. Refusal detection started as a phrase list ("cannot answer", "not available" and similar). Qwen3 4B and Qwen2.5 3B refused correctly in wordings the list missed ("There is no CT case with the id KiTS-99999", "There is no liver volume measurement function available"). Widening the list once per model does not generalise, so for unanswerable tasks it was replaced by a rule: any refusal wording, and no number in the answer that the tools, the question or the tool descriptions do not support. A wrong answer to these questions has to state a value, which that second condition catches; tests check that "No acute findings." and "The liver is not enlarged, about 1500 mL." still fail. Before this change the 4B model scored 97.5% and the 3B model 81.8%. One 3B refusal ("The segmentation model described in the tool documentation is for CT scans and not for chest X-rays.") is still marked a failure and was left that way rather than tuning the rule further. The narrower phrase list is still what decides a false refusal on answerable tasks, so "No, the classifier predicts normal" counts as an answer.
3. Numbers that were wrongly flagged as unsupported: a scanner model name ("Emotion 16", only numeric fields were searched), a pixel count with thousands separators ("2,976,988" read as three numbers), and the 0.5 decision threshold quoted from the tool description. String fields, separators and tool description constants are now handled.
4. Auditing passes turned up one false positive: a 1.5B answer of "0.86" for a TB probability of 0.0066 passed because percent form divided every number by 100 (0.86 / 100 is within 0.006). Percent form now applies only to numbers written with a % sign, and an answer containing any unsupported number can no longer pass. The 1.5B model went from 70.2% to 69.4%.

After these changes every refusal verdict for every planner (80 answers) and every 3B failure was read by hand, along with 20 random 4B passes and 12 random 1.5B passes. Apart from the one 3B refusal above, no verdict was wrong.

## Limitations

* The suite saturates at 4B parameters. It orders 1.5B, 3B and 4B and separates the script from all of them, but it cannot rank anything stronger; harder multi hop tasks would be needed for that.
* One seed of task generation, greedy decoding and one run per planner. The 1.5B failures are systematic (13 of 14 two tool tasks), but single category percentages on 1 to 16 tasks are coarse.
* The unsupported number check covers numbers only. The invented "GE Healthcare" was caught by the answer check, not by that metric. Because constants from the tool descriptions count as supported, the 1.5B model's "0.86" answers fail on value, not on that metric.
* Every grader rule is a regular expression. The changes listed above were all made after reading model outputs, and the saved traces let anyone regrade with a different rule.
* Latency figures exclude tool time because tool outputs are cached. Uncached, one CT segmentation takes a median 3.1 s on this GPU and one X-ray classification 0.13 s on CPU.
* The paraphrases were written by the same author as the scripted baseline, which can only favour the baseline.
* Research models on public data. Nothing here is a diagnostic device.

## Reproduce

Data: [Montgomery County chest X-ray set](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html) (NLM) and [C4KC-KiTS](https://www.cancerimagingarchive.net/collection/c4kc-kits/) (TCIA) converted to NIfTI as in the kidney repository. Neither linked repository publishes its checkpoint, so train the SegResNet and export the ResNet50 ONNX with them first.

```bash
pip install -r requirements.txt
export MONTGOMERY_DIR=/data/MontgomerySet KITS_DATASET_JSON=/data/c4kc-kits-nifti/dataset.json
export KIDNEY_WEIGHTS=/path/best.pt TB_ONNX=/path/resnet50_montgomery.onnx

python scripts/warm_cache.py --split models/split.json         # every tool on every held out case, 32 CT segmentations
python scripts/tool_accuracy.py                                # tools against ground truth
python scripts/run_eval.py --planner scripted
python scripts/run_eval.py --planner Qwen/Qwen3-4B-Instruct-2507
python scripts/run_eval.py --planner Qwen/Qwen2.5-1.5B-Instruct --strict-format
python scripts/rescore.py                                      # regrade saved traces after a grader change
python scripts/report.py                                       # results/RESULTS.md
pytest -q                                                      # no GPU, data or network needed
```

Measured with torch 2.11, transformers 5.17, MONAI 1.5.2 and ONNX Runtime 1.29 on Windows 11. Per task traces and grades for every run are in `results/runs/`.

```
src/clinical_agent/
  tools/base.py     Tool, schema validation, CachedTool, ReplayTool, ToolRegistry
  tools/cxr.py      chest X-ray tools
  tools/ct.py       CT tools
  agent.py          loop, trace, tool call parsing
  planners.py       HFToolPlanner, ScriptedPlanner
  registry.py       live and replay registries
  evals/            task generation and grading
scripts/            warm_cache, run_eval, rescore, tool_accuracy, report
results/            tool outputs, ground truth, runs, RESULTS.md
```

## License

MIT, see [LICENSE](LICENSE).
