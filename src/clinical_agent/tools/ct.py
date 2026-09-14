"""Abdominal CT tools over the C4KC-KiTS kidney tumor collection.

The segmentation tool runs a trained MONAI SegResNet (kidney-tumor-ct-segmentation repository) with
the preprocessing and sliding window settings that model was validated with, then measures the
prediction on the 1.5 mm isotropic grid.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from .base import Tool, ToolError

CASE_RE = re.compile(r"^KiTS-\d{5}$")
VOXEL_ML = 1.5 ** 3 / 1000.0  # one 1.5 mm isotropic voxel in millilitres


class KitsIndex:
    def __init__(self, dataset_json: str | Path, path_map: tuple[str, str] | None = None):
        items = json.load(open(dataset_json))
        fix = (lambda p: p.replace("\\", "/").replace(*path_map)) if path_map else (lambda p: p.replace("\\", "/"))
        self.items = {it["patient_id"]: {**it, "image": fix(it["image"]), "label": fix(it["label"])} for it in items}

    def case_ids(self) -> list[str]:
        return sorted(self.items)

    def get(self, case_id: str) -> dict:
        if not CASE_RE.match(case_id or ""):
            raise ToolError(f"{case_id!r} is not a CT case id; expected the form KiTS-00123")
        item = self.items.get(case_id)
        if item is None:
            raise ToolError(f"no CT case with id {case_id}")
        return item


def component_stats(mask: np.ndarray) -> tuple[int, float]:
    """Number of connected components and the longest bounding box edge of the largest, in mm."""
    from scipy import ndimage

    labels, n = ndimage.label(mask)
    if n == 0:
        return 0, 0.0
    sizes = ndimage.sum(mask, labels, index=range(1, n + 1))
    largest = int(np.argmax(sizes)) + 1
    sl = ndimage.find_objects((labels == largest).astype(np.int32))[0]
    extent = max(s.stop - s.start for s in sl) * 1.5
    return n, float(extent)


class KidneySegmentationTool(Tool):
    name = "ct_kidney_tumor_segmentation"
    description = (
        "Segments the kidneys and any renal tumor on one contrast enhanced abdominal CT with a trained "
        "3D SegResNet, then measures the result. Returns kidney volume and tumor volume in millilitres, "
        "whether tumor tissue was found, the number of separate tumor regions, and the largest tumor "
        "extent in millimetres. It is a research model (held out Dice 0.92 kidney, 0.67 tumor), not a "
        "diagnostic device. Only accepts CT case ids of the form KiTS-00123. Takes several seconds."
    )
    parameters = {
        "type": "object",
        "properties": {"case_id": {"type": "string", "description": "CT case id, e.g. KiTS-00037"}},
        "required": ["case_id"],
        "additionalProperties": False,
    }

    def __init__(self, index: KitsIndex, weights: str | Path, device: str | None = None, min_tumor_ml: float = 0.5):
        import torch
        from monai.networks.nets import SegResNet

        self.index = index
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = SegResNet(spatial_dims=3, in_channels=1, out_channels=3, init_filters=16,
                               blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1))
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.to(self.device).eval()
        self.min_tumor_ml = min_tumor_ml
        self._transforms = None

    def transforms(self):
        if self._transforms is None:
            from monai.transforms import (Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, Orientationd,
                                          ScaleIntensityRanged, Spacingd)
            self._transforms = Compose([
                LoadImaged(keys="image"), EnsureChannelFirstd(keys="image"),
                Orientationd(keys="image", axcodes="RAS"),
                Spacingd(keys="image", pixdim=(1.5, 1.5, 1.5), mode="bilinear"),
                ScaleIntensityRanged(keys="image", a_min=-200.0, a_max=300.0, b_min=0.0, b_max=1.0, clip=True),
                EnsureTyped(keys="image"),
            ])
        return self._transforms

    def predict(self, image_path: str) -> np.ndarray:
        from monai.inferers import sliding_window_inference

        x = self.transforms()({"image": image_path})["image"].unsqueeze(0).to(self.device)
        with self.torch.no_grad(), self.torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            logits = sliding_window_inference(x, (96, 96, 96), 4, self.model, overlap=0.5, mode="gaussian")
        return self.torch.argmax(logits.float(), dim=1)[0].cpu().numpy().astype(np.uint8)

    def _run(self, case_id: str) -> dict:
        item = self.index.get(case_id)
        if not os.path.exists(item["image"]):
            raise ToolError(f"CT image for {case_id} is not available on this machine")
        pred = self.predict(item["image"])
        kidney_ml = float((pred == 1).sum() * VOXEL_ML)
        tumor = pred == 2
        tumor_ml = float(tumor.sum() * VOXEL_ML)
        n_regions, extent = component_stats(tumor)
        return {"case_id": case_id, "kidney_volume_ml": round(kidney_ml, 1), "tumor_volume_ml": round(tumor_ml, 1),
                "tumor_found": tumor_ml >= self.min_tumor_ml, "tumor_regions": int(n_regions),
                "largest_tumor_extent_mm": round(extent, 1)}


class CTStudyInfoTool(Tool):
    name = "ct_study_info"
    description = (
        "Returns patient sex and age in years and the scanner manufacturer and model for one abdominal CT "
        "study. It does not return any findings. Only accepts CT case ids of the form KiTS-00123."
    )
    parameters = KidneySegmentationTool.parameters

    def __init__(self, index: KitsIndex):
        self.index = index

    def _run(self, case_id: str) -> dict:
        item = self.index.get(case_id)
        age = re.match(r"0*(\d+)", str(item.get("age", "")))
        sex = {"M": "male", "F": "female"}.get(str(item.get("sex", "")).upper(), "unknown")
        return {"case_id": case_id, "sex": sex, "age_years": int(age.group(1)) if age else None,
                "scanner_manufacturer": item.get("manufacturer"), "scanner_model": item.get("model")}


def default_kits_dataset() -> str:
    return os.environ.get("KITS_DATASET_JSON", "data/c4kc-kits-nifti/dataset.json")


def default_kidney_weights() -> str:
    return os.environ.get("KIDNEY_WEIGHTS", "models/segresnet_kits.pt")
