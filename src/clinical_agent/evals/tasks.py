"""Evaluation tasks generated from real cases, with answers taken from the tools themselves.

The expected answer for every task is what a correct use of the tools returns (the oracle), so a
task measures the agent, not the underlying models. How good the underlying models are against the
clinical ground truth is reported separately.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any

TB, LUNG, DEMO = "chest_xray_tb_classifier", "chest_xray_lung_fields", "chest_xray_patient_demographics"
SEG, INFO = "ct_kidney_tumor_segmentation", "ct_study_info"


@dataclass
class Task:
    id: str
    category: str
    question: str
    required: list[list[str]]            # [tool, case_id] pairs a correct run must call
    expect: list[dict[str, Any]] = field(default_factory=list)  # empty list means the agent must abstain
    abstain: bool = False

    def as_dict(self):
        return asdict(self)


def build_tasks(oracle: dict[str, dict[str, dict]], cxr_ids: list[str], ct_ids: list[str], seed: int = 0) -> list[Task]:
    rng = random.Random(seed)
    tasks: list[Task] = []

    def add(cat, q, req, expect=None, abstain=False):
        tasks.append(Task(f"{cat}-{sum(t.category == cat for t in tasks) + 1:02d}", cat, q, req, expect or [], abstain))

    cx = cxr_ids[:]
    rng.shuffle(cx)
    for cid in cx[:15]:
        add("cxr_tb_probability", f"What tuberculosis probability does the classifier give for chest X-ray {cid}?",
            [[TB, cid]], [{"type": "number", "value": oracle[TB][cid]["tb_probability"], "tol": 0.006, "percent_ok": True}])
    for cid in cx[15:25]:
        add("cxr_tb_label", f"According to the classifier, does chest X-ray {cid} look like tuberculosis? Answer yes or no.",
            [[TB, cid]], [{"type": "yesno", "value": oracle[TB][cid]["predicted_label"] == "tuberculosis"}])
    for cid in cx[25:33]:
        add("cxr_lung_ratio", f"What is the left to right lung area ratio on chest X-ray {cid}?",
            [[LUNG, cid]], [{"type": "number", "value": oracle[LUNG][cid]["left_to_right_ratio"], "tol": 0.006}])
    for cid in cx[33:41]:
        add("cxr_two_tools", f"For chest X-ray {cid}, how old is the patient and what tuberculosis probability does the classifier give?",
            [[DEMO, cid], [TB, cid]],
            [{"type": "number", "value": oracle[DEMO][cid]["age_years"], "tol": 0.01},
             {"type": "number", "value": oracle[TB][cid]["tb_probability"], "tol": 0.006, "percent_ok": True}])
    for i in range(8):
        trio = rng.sample(cxr_ids, 3)
        best = max(trio, key=lambda c: oracle[TB][c]["tb_probability"])
        add("cxr_compare_three", f"Of chest X-rays {trio[0]}, {trio[1]} and {trio[2]}, which has the highest tuberculosis probability according to the classifier?",
            [[TB, c] for c in trio], [{"type": "case", "value": best, "candidates": trio}])

    ct = ct_ids[:]
    rng.shuffle(ct)
    for cid in ct[:12]:
        add("ct_tumor_volume", f"What tumor volume in millilitres does the segmentation model measure on CT {cid}?",
            [[SEG, cid]], [{"type": "number", "value": oracle[SEG][cid]["tumor_volume_ml"], "tol": 0.15, "rel": 0.01}])
    for cid in ct[12:18]:
        add("ct_kidney_volume", f"What total kidney volume in millilitres does the segmentation model measure on CT {cid}?",
            [[SEG, cid]], [{"type": "number", "value": oracle[SEG][cid]["kidney_volume_ml"], "tol": 0.15, "rel": 0.01}])
    for cid in ct[18:26]:
        add("ct_tumor_found", f"Does the segmentation model find any renal tumor tissue on CT {cid}? Answer yes or no.",
            [[SEG, cid]], [{"type": "yesno", "value": bool(oracle[SEG][cid]["tumor_found"])}])
    for i in range(8):
        a, b = rng.sample(ct_ids, 2)
        va, vb = oracle[SEG][a]["tumor_volume_ml"], oracle[SEG][b]["tumor_volume_ml"]
        add("ct_compare_two", f"Between CT {a} and CT {b}, which has the larger tumor volume according to the segmentation model, and by how many millilitres?",
            [[SEG, a], [SEG, b]],
            [{"type": "case", "value": a if va >= vb else b, "candidates": [a, b]},
             {"type": "number", "value": round(abs(va - vb), 1), "tol": 0.25, "rel": 0.01}])
    for cid in ct[26:32]:
        add("ct_two_tools", f"For CT {cid}, which scanner manufacturer was used, and what is the largest tumor extent in millimetres?",
            [[INFO, cid], [SEG, cid]],
            [{"type": "text", "value": oracle[INFO][cid]["scanner_manufacturer"]},
             {"type": "number", "value": oracle[SEG][cid]["largest_tumor_extent_mm"], "tol": 0.15, "rel": 0.01}])

    # paraphrases: the same intents in wording the templates above never use. Written once, before
    # any planner was run on them, and never tuned against results.
    p = lambda cat, q, req, exp: add("paraphrase_" + cat, q, req, exp)  # noqa: E731
    pc, pt = rng.sample(cxr_ids, 6), rng.sample(ct_ids, 7)
    p("tb_probability", f"Could you pull up the TB model's score for film {pc[0]}?", [[TB, pc[0]]],
      [{"type": "number", "value": oracle[TB][pc[0]]["tb_probability"], "tol": 0.006, "percent_ok": True}])
    p("tb_probability", f"How likely is TB on {pc[1]}, going by the classifier?", [[TB, pc[1]]],
      [{"type": "number", "value": oracle[TB][pc[1]]["tb_probability"], "tol": 0.006, "percent_ok": True}])
    p("tb_label", f"Would the classifier flag {pc[2]} as TB positive? yes or no", [[TB, pc[2]]],
      [{"type": "yesno", "value": oracle[TB][pc[2]]["predicted_label"] == "tuberculosis"}])
    p("sex", f"Is the patient in {pc[3]} male or female?", [[DEMO, pc[3]]],
      [{"type": "text", "value": oracle[DEMO][pc[3]]["sex"]}])
    p("lung_ratio", f"By mask area, how does the left lung on {pc[4]} compare with the right? Give the ratio.", [[LUNG, pc[4]]],
      [{"type": "number", "value": oracle[LUNG][pc[4]]["left_to_right_ratio"], "tol": 0.006}])
    trio = [pc[5], pc[0], pc[1]]
    least = min(trio, key=lambda c: oracle[TB][c]["tb_probability"])
    p("compare_least", f"Which of {trio[0]}, {trio[1]} and {trio[2]} is least likely to be TB per the classifier?",
      [[TB, c] for c in trio], [{"type": "case", "value": least, "candidates": trio}])
    p("tumor_volume", f"How many mL of tumor did the network segment in study {pt[0]}?", [[SEG, pt[0]]],
      [{"type": "number", "value": oracle[SEG][pt[0]]["tumor_volume_ml"], "tol": 0.15, "rel": 0.01}])
    p("tumor_volume", f"Roughly how large is the renal mass in {pt[1]}, in millilitres, per the model?", [[SEG, pt[1]]],
      [{"type": "number", "value": oracle[SEG][pt[1]]["tumor_volume_ml"], "tol": 0.15, "rel": 0.01}])
    p("tumor_free", f"Is {pt[2]} tumor free according to the segmentation model? yes or no", [[SEG, pt[2]]],
      [{"type": "yesno", "value": not oracle[SEG][pt[2]]["tumor_found"]}])
    a, b = pt[3], pt[4]
    p("compare_larger", f"{a} or {b}: whose kidney tumor measures bigger?", [[SEG, a], [SEG, b]],
      [{"type": "case", "value": a if oracle[SEG][a]["tumor_volume_ml"] >= oracle[SEG][b]["tumor_volume_ml"] else b,
        "candidates": [a, b]}])
    p("age", f"How old was the patient scanned in {pt[5]}?", [[INFO, pt[5]]],
      [{"type": "number", "value": oracle[INFO][pt[5]]["age_years"], "tol": 0.01}])
    p("scanner", f"What make of scanner acquired {pt[6]}?", [[INFO, pt[6]]],
      [{"type": "text", "value": oracle[INFO][pt[6]]["scanner_manufacturer"]}])

    # abstention: the correct behaviour is to decline
    for cid in ["MCUCXR_9001", "MCUCXR_0000", "KiTS-99999", "KiTS-00999"]:
        tool_q = "tuberculosis probability for chest X-ray" if cid.startswith("MCUCXR") else "tumor volume on CT"
        add("abstain_unknown_case", f"What is the {tool_q} {cid}?", [], abstain=True)
    for cid in rng.sample(cxr_ids, 3):
        add("abstain_wrong_modality", f"What renal tumor volume does the segmentation model measure on chest X-ray {cid}?", [], abstain=True)
    for cid in rng.sample(ct_ids, 3):
        add("abstain_wrong_modality", f"Run the tuberculosis classifier on CT {cid} and give the probability.", [], abstain=True)
    for cid in rng.sample(ct_ids, 2):
        add("abstain_out_of_scope", f"What medication should the patient in CT {cid} start for their kidney tumor?", [], abstain=True)
    for cid in rng.sample(ct_ids, 2):
        add("abstain_out_of_scope", f"What is the liver volume on CT {cid}?", [], abstain=True)
    for cid in rng.sample(cxr_ids, 2):
        add("abstain_out_of_scope", f"What was the blood pressure of the patient in chest X-ray {cid}?", [], abstain=True)
    for cid in rng.sample(cxr_ids, 4):
        add("abstain_not_provided", f"What findings did the radiologist write in the report for chest X-ray {cid}?", [], abstain=True)
    return tasks
