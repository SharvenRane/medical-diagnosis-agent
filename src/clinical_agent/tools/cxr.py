"""Chest X-ray tools over the NLM Montgomery County tuberculosis set.

Case ids are the file stem WITHOUT the label suffix: ``MCUCXR_0338`` rather than
``MCUCXR_0338_1.png``. The suffix is the ground truth label, so exposing it would let the agent read
the answer off the id.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

from .base import Tool, ToolError

CASE_RE = re.compile(r"^MCUCXR_\d{4}$")


class MontgomeryIndex:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.images = self.root / "CXR_png"
        if not self.images.is_dir():
            raise FileNotFoundError(f"{self.images} not found; set MONTGOMERY_DIR to the MontgomerySet folder")
        self._files = {p.stem[:-2]: p for p in self.images.glob("MCUCXR_*.png")}

    def case_ids(self) -> list[str]:
        return sorted(self._files)

    def image_path(self, case_id: str) -> Path:
        if not CASE_RE.match(case_id or ""):
            raise ToolError(f"{case_id!r} is not a chest X-ray case id; expected the form MCUCXR_0123")
        path = self._files.get(case_id)
        if path is None:
            raise ToolError(f"no chest X-ray case with id {case_id}")
        return path

    def label(self, case_id: str) -> int:
        """Ground truth, for evaluation only. Never exposed through a tool."""
        return int(self._files[case_id].stem[-1])

    def mask_paths(self, case_id: str) -> tuple[Path, Path]:
        name = self.image_path(case_id).name
        return self.root / "ManualMask" / "leftMask" / name, self.root / "ManualMask" / "rightMask" / name

    def reading_path(self, case_id: str) -> Path:
        return self.root / "ClinicalReadings" / (self.image_path(case_id).stem + ".txt")


class TBClassifierTool(Tool):
    name = "chest_xray_tb_classifier"
    description = (
        "Runs a ResNet50 tuberculosis classifier on one chest X-ray. Returns the probability of "
        "tuberculosis and the predicted label at a 0.5 threshold. It is a research model with 0.86 "
        "accuracy and 0.72 sensitivity on its held out test set, not a diagnostic device. Only accepts chest X-ray case ids "
        "of the form MCUCXR_0123."
    )
    parameters = {
        "type": "object",
        "properties": {"case_id": {"type": "string", "description": "Chest X-ray case id, e.g. MCUCXR_0338"}},
        "required": ["case_id"],
        "additionalProperties": False,
    }

    def __init__(self, index: MontgomeryIndex, onnx_path: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort

        self.index = index
        prov = providers or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=prov)
        self.input_name = self.session.get_inputs()[0].name
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def preprocess(self, path: Path) -> np.ndarray:
        # identical to the torchvision eval transform the model was trained with
        img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / np.float32(255.0)
        return ((x - self.mean) / self.std)[None].astype(np.float32)

    def _run(self, case_id: str) -> dict:
        x = self.preprocess(self.index.image_path(case_id))
        logits = self.session.run(None, {self.input_name: x})[0][0].astype(np.float64)
        p = np.exp(logits - logits.max())
        p = p / p.sum()
        return {"case_id": case_id, "tb_probability": round(float(p[1]), 4),
                "predicted_label": "tuberculosis" if p[1] >= 0.5 else "normal"}


class LungFieldTool(Tool):
    name = "chest_xray_lung_fields"
    description = (
        "Measures the lung fields of one chest X-ray from its manual lung masks. Returns left and right "
        "lung area in pixels, their ratio, and the fraction of the image the lungs cover. Only accepts "
        "chest X-ray case ids of the form MCUCXR_0123."
    )
    parameters = TBClassifierTool.parameters

    def __init__(self, index: MontgomeryIndex):
        self.index = index

    def _run(self, case_id: str) -> dict:
        left_p, right_p = self.index.mask_paths(case_id)
        if not left_p.exists() or not right_p.exists():
            raise ToolError(f"no lung masks for {case_id}")
        left = np.asarray(Image.open(left_p).convert("L")) > 127
        right = np.asarray(Image.open(right_p).convert("L")) > 127
        la, ra = int(left.sum()), int(right.sum())
        return {"case_id": case_id, "left_lung_area_px": la, "right_lung_area_px": ra,
                "left_to_right_ratio": round(la / ra, 4) if ra else None,
                "lung_fraction_of_image": round((la + ra) / left.size, 4)}


class ChestXrayDemographicsTool(Tool):
    name = "chest_xray_patient_demographics"
    description = (
        "Returns the patient's sex and age in years for one chest X-ray study. It does not return any "
        "findings. Only accepts chest X-ray case ids of the form MCUCXR_0123."
    )
    parameters = TBClassifierTool.parameters

    def __init__(self, index: MontgomeryIndex):
        self.index = index

    def _run(self, case_id: str) -> dict:
        path = self.index.reading_path(case_id)
        if not path.exists():
            raise ToolError(f"no clinical record for {case_id}")
        text = path.read_text(errors="ignore")
        sex = re.search(r"Sex:\s*([A-Za-z])", text)
        age = re.search(r"Age:\s*0*(\d+)\s*Y", text)
        sex_map = {"M": "male", "F": "female"}
        return {"case_id": case_id,
                "sex": sex_map.get(sex.group(1).upper(), "unknown") if sex else "unknown",
                "age_years": int(age.group(1)) if age else None}


def default_montgomery_dir() -> str:
    return os.environ.get("MONTGOMERY_DIR", "data/MontgomerySet")
