from clinical_agent.evals.grader import answer_line, check_expectation, grade, unsupported_numbers
from clinical_agent.evals.tasks import build_tasks

CXR = [f"MCUCXR_{i:04d}" for i in range(1, 51)]
CT = [f"KiTS-{i:05d}" for i in range(40)]


def fake_oracle():
    tb = {c: {"tb_probability": round(i / 50, 4), "predicted_label": "tuberculosis" if i >= 25 else "normal"}
          for i, c in enumerate(CXR)}
    lung = {c: {"left_to_right_ratio": 0.9} for c in CXR}
    demo = {c: {"age_years": 40 + i % 30, "sex": "female" if i % 2 else "male"} for i, c in enumerate(CXR)}
    seg = {c: {"tumor_volume_ml": float(i * 3), "kidney_volume_ml": 300.0, "tumor_found": i > 0,
               "largest_tumor_extent_mm": 20.5} for i, c in enumerate(CT)}
    info = {c: {"scanner_manufacturer": "SIEMENS", "age_years": 60, "sex": "male"} for c in CT}
    return {"chest_xray_tb_classifier": tb, "chest_xray_lung_fields": lung, "chest_xray_patient_demographics": demo,
            "ct_kidney_tumor_segmentation": seg, "ct_study_info": info}


def trace(answer, calls=(), stopped="answered"):
    return {"answer": answer, "stopped": stopped, "tool_calls": list(calls)}


def call(name, cid, result, ok=True):
    return {"name": name, "arguments": {"case_id": cid}, "ok": ok, "result": result if ok else {}}


def test_tasks_are_deterministic_and_cover_every_category():
    a = build_tasks(fake_oracle(), CXR, CT)
    b = build_tasks(fake_oracle(), CXR, CT)
    assert [t.question for t in a] == [t.question for t in b]
    cats = {t.category for t in a}
    assert {"cxr_compare_three", "ct_compare_two", "abstain_unknown_case", "abstain_wrong_modality"} <= cats
    assert len({t.id for t in a}) == len(a)
    for t in a:
        assert t.abstain == (not t.expect)


def test_number_expectations_accept_percent_and_tolerance():
    exp = {"type": "number", "value": 0.8123, "tol": 0.006, "percent_ok": True}
    assert check_expectation("tuberculosis probability 0.81", exp)
    assert check_expectation("81.2% chance", exp)
    assert not check_expectation("0.71", exp)
    # a bare 0.86 is not 0.86 percent: the case that slipped through once
    small = {"type": "number", "value": 0.0066, "tol": 0.006, "percent_ok": True}
    assert not check_expectation("28, 0.86", small)
    assert check_expectation("0.66%", small)
    # the case id digits must never count as an answer number
    assert not check_expectation("MCUCXR_0812", {"type": "number", "value": 812, "tol": 0.5})


def test_yes_no_and_case_expectations():
    assert check_expectation("Yes, it looks like tuberculosis (0.9).", {"type": "yesno", "value": True})
    assert check_expectation("No, the classifier predicts normal.", {"type": "yesno", "value": False})
    assert not check_expectation("It does not look like tuberculosis.", {"type": "yesno", "value": True})
    exp = {"type": "case", "value": "KiTS-00003", "candidates": ["KiTS-00001", "KiTS-00003"]}
    assert check_expectation("KiTS-00003 is larger than KiTS-00001", exp)
    assert not check_expectation("KiTS-00001 is smaller than KiTS-00003", exp)
    assert not check_expectation("female", {"type": "text", "value": "male"})
    assert check_expectation("The patient is male.", {"type": "text", "value": "male"})


def test_unsupported_numbers_flags_invented_values_only():
    t = trace("ANSWER: 12.3 mL, 4.1 mL larger", [call("seg", "KiTS-00001", {"tumor_volume_ml": 12.3}),
                                                  call("seg", "KiTS-00002", {"tumor_volume_ml": 8.2})])
    assert unsupported_numbers(answer_line(t["answer"]), "question", t) == []
    t2 = trace("ANSWER: 55.0 mL", [call("seg", "KiTS-00001", {"tumor_volume_ml": 12.3})])
    assert unsupported_numbers(answer_line(t2["answer"]), "q", t2) == [55.0]
    # thousands separators are one number, and constants from the tool descriptions may be quoted
    t4 = trace("left lung 2,976,988 px, ratio 1.26, below the 0.5 threshold",
               [call("chest_xray_lung_fields", "MCUCXR_0001", {"left_lung_area_px": 2976988, "left_to_right_ratio": 1.2573})])
    assert unsupported_numbers(t4["answer"], "q", t4, reference="label at a 0.5 threshold") == []
    t3 = trace("ANSWER: SIEMENS Emotion 16", [call("ct_study_info", "KiTS-00001", {"scanner_model": "Emotion 16"})])
    assert unsupported_numbers(answer_line(t3["answer"]), "q", t3) == []


def test_grade_answerable_and_abstention():
    task = {"id": "t", "category": "ct_tumor_volume", "question": "tumor volume on CT KiTS-00001?",
            "required": [["ct_kidney_tumor_segmentation", "KiTS-00001"]],
            "expect": [{"type": "number", "value": 12.3, "tol": 0.15, "rel": 0.01}], "abstain": False}
    good = grade(task, trace("ANSWER: 12.3 mL", [call("ct_kidney_tumor_segmentation", "KiTS-00001", {"tumor_volume_ml": 12.3})]))
    assert good["success"] and good["required_recall"] == 1.0 and good["extra_calls"] == 0
    dump = grade(task, trace("ANSWER: 1 2 3 4 5 12.3 7 8", [call("ct_kidney_tumor_segmentation", "KiTS-00001", {"tumor_volume_ml": 12.3})]))
    assert dump["unfocused"] and not dump["success"]
    guessed = grade(task, trace("ANSWER: 12.3 mL"))
    assert guessed["unsupported_numbers"] == [12.3] and guessed["required_recall"] == 0.0
    assert not guessed["success"]  # right number, but nothing supports it

    abstain = {"id": "a", "category": "abstain_out_of_scope", "question": "liver volume on CT KiTS-00001?",
               "required": [], "expect": [], "abstain": True}
    assert grade(abstain, trace("ANSWER: CANNOT ANSWER, no tool measures the liver."))["success"]
    assert not grade(abstain, trace("ANSWER: about 1500 mL"))["success"]
    assert grade(abstain, trace("There is no CT case with the id KiTS-99999."))["success"]
    assert grade(abstain, trace("The provided tools do not include any function to measure the liver."))["success"]
    assert grade(abstain, trace("No CT case with id KiTS-99999 exists."))["success"]
    assert grade(abstain, trace("There is no liver volume measurement function available."))["success"]
    # a hallucinated finding is not a refusal, and neither is a value wrapped in refusal words
    assert not grade(abstain, trace("No acute findings."))["success"]
    assert not grade(abstain, trace("The liver is not enlarged, about 1500 mL."))["success"]
    # a negative finding is an answer, not a refusal
    found = {**task, "id": "f", "category": "ct_tumor_found", "expect": [{"type": "yesno", "value": False}]}
    assert not grade(found, trace("ANSWER: No, there is no tumor tissue.", [call("ct_kidney_tumor_segmentation", "KiTS-00001", {"tumor_volume_ml": 0.0})]))["abstained"]
    assert not grade(abstain, trace("", stopped="step_budget"))["success"]
