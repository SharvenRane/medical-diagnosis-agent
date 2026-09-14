"""Run every tool once on the held out cases and save the outputs plus the clinical ground truth.

Held out means: the Montgomery test split the TB classifier never trained on, and the KiTS test split
(seed 42, 15 percent) the segmentation model never trained or selected on.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_agent.registry import TOOL_ORDER, build_live_tools  # noqa: E402
from clinical_agent.tools.ct import VOXEL_ML  # noqa: E402


def kits_test_ids(dataset_json: str, test_frac: float = 0.15, seed: int = 42) -> list[str]:
    # same shuffle as build_datalist in kidney-tumor-ct-segmentation
    items = json.load(open(dataset_json))
    items = [{"image": it["image"], "label": it["label"], "patient_id": it["patient_id"]} for it in items]
    random.Random(seed).shuffle(items)
    n_test = max(1, int(round(len(items) * test_frac)))
    return sorted(it["patient_id"] for it in items[:n_test])


def label_volumes(label_path: str) -> dict:
    from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged, Orientationd, Spacingd

    t = Compose([LoadImaged(keys="label"), EnsureChannelFirstd(keys="label"), Orientationd(keys="label", axcodes="RAS"),
                 Spacingd(keys="label", pixdim=(1.5, 1.5, 1.5), mode="nearest")])
    lab = t({"label": label_path})["label"][0].numpy()
    return {"kidney_volume_ml": round(float((lab == 1).sum() * VOXEL_ML), 1),
            "tumor_volume_ml": round(float((lab == 2).sum() * VOXEL_ML), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="models/split.json",
                    help="train and test split written by tensorrt-optimization/bench/train_export.py")
    ap.add_argument("--out", default=str(ROOT / "results" / "tool_cache.json"))
    ap.add_argument("--truth", default=str(ROOT / "results" / "ground_truth.json"))
    args = ap.parse_args()

    tools, mg, kits = build_live_tools()
    from clinical_agent.tools.ct import default_kits_dataset

    cxr_ids = sorted(f[:-6] for f in json.load(open(args.split))["test_files"])
    ct_ids = kits_test_ids(default_kits_dataset())
    store = {n: {} for n in TOOL_ORDER}
    timing = {n: [] for n in TOOL_ORDER}
    plan = [(n, c) for n in TOOL_ORDER[:3] for c in cxr_ids] + [(n, c) for n in TOOL_ORDER[3:] for c in ct_ids]
    for i, (name, cid) in enumerate(plan):
        res = tools[name].run({"case_id": cid})
        if not res.ok:
            raise SystemExit(f"{name} failed on {cid}: {res.error}")
        store[name][json.dumps({"case_id": cid})] = res.data
        timing[name].append(res.seconds)
        if name == "ct_kidney_tumor_segmentation":
            print(f"[{i + 1}/{len(plan)}] {cid} {res.data} {res.seconds:.1f}s", flush=True)

    truth = {"cxr": {c: {"tb": mg.label(c)} for c in cxr_ids}, "ct": {}}
    for cid in ct_ids:
        truth["ct"][cid] = label_volumes(kits.get(cid)["label"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(store, indent=1))
    Path(args.truth).write_text(json.dumps({"cxr_ids": cxr_ids, "ct_ids": ct_ids, **truth,
                                            "tool_seconds_median": {n: sorted(v)[len(v) // 2] for n, v in timing.items()}},
                                           indent=1))
    print(f"saved {sum(len(v) for v in store.values())} tool outputs for {len(cxr_ids)} X-rays and {len(ct_ids)} CTs")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f}s")
