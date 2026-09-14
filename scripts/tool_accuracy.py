"""How right are the tools themselves? Compares saved tool outputs with the clinical ground truth.

The agent evaluation grades against what the tools return. This is the other half: an agent that
uses the tools perfectly is still only as right as they are.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    cache = json.loads((ROOT / "results" / "tool_cache.json").read_text())
    truth = json.loads((ROOT / "results" / "ground_truth.json").read_text())
    row = lambda tool, cid: cache[tool][json.dumps({"case_id": cid})]  # noqa: E731

    tb = [(row("chest_xray_tb_classifier", c)["predicted_label"] == "tuberculosis", truth["cxr"][c]["tb"] == 1)
          for c in truth["cxr_ids"]]
    tp = sum(p and t for p, t in tb)
    tn = sum((not p) and (not t) for p, t in tb)
    pos = sum(t for _, t in tb)

    seg = [(row("ct_kidney_tumor_segmentation", c), truth["ct"][c]) for c in truth["ct_ids"]]
    tumor_err = [abs(p["tumor_volume_ml"] - g["tumor_volume_ml"]) for p, g in seg]
    kidney_err = [abs(p["kidney_volume_ml"] - g["kidney_volume_ml"]) for p, g in seg]
    rel_tumor = [abs(p["tumor_volume_ml"] - g["tumor_volume_ml"]) / g["tumor_volume_ml"] for p, g in seg if g["tumor_volume_ml"] > 0]
    out = {
        "tb_classifier": {"cases": len(tb), "accuracy": round((tp + tn) / len(tb), 4),
                          "sensitivity": round(tp / pos, 4), "specificity": round(tn / (len(tb) - pos), 4)},
        "kidney_segmentation": {
            "cases": len(seg),
            "tumor_found_when_present": round(sum(p["tumor_found"] for p, g in seg if g["tumor_volume_ml"] > 0)
                                              / sum(g["tumor_volume_ml"] > 0 for _, g in seg), 4),
            "tumor_volume_abs_error_ml_median": round(statistics.median(tumor_err), 1),
            "tumor_volume_rel_error_median": round(statistics.median(rel_tumor), 3),
            "kidney_volume_abs_error_ml_median": round(statistics.median(kidney_err), 1),
            "worst_tumor_case": max(((p["case_id"], p["tumor_volume_ml"], g["tumor_volume_ml"]) for p, g in seg),
                                    key=lambda x: abs(x[1] - x[2])),
        },
    }
    (ROOT / "results" / "tool_accuracy.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
