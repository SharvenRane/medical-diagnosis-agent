"""Builds the tool registry from local data and model paths (all configurable by environment variable)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .tools.base import ReplayTool, Tool, ToolRegistry
from .tools.ct import CTStudyInfoTool, KidneySegmentationTool, KitsIndex, default_kidney_weights, default_kits_dataset
from .tools.cxr import (ChestXrayDemographicsTool, LungFieldTool, MontgomeryIndex, TBClassifierTool,
                        default_montgomery_dir)

TOOL_ORDER = ["chest_xray_tb_classifier", "chest_xray_lung_fields", "chest_xray_patient_demographics",
              "ct_kidney_tumor_segmentation", "ct_study_info"]


def tool_descriptions() -> str:
    """Every tool description the model is shown, for grading which constants it may quote."""
    classes = [TBClassifierTool, LungFieldTool, ChestXrayDemographicsTool, KidneySegmentationTool, CTStudyInfoTool]
    return "\n".join(c.description for c in classes)


def default_tb_onnx() -> str:
    return os.environ.get("TB_ONNX", "models/resnet50_montgomery.onnx")


def build_live_tools() -> tuple[dict[str, Tool], MontgomeryIndex, KitsIndex]:
    mg = MontgomeryIndex(default_montgomery_dir())
    kits = KitsIndex(default_kits_dataset())
    tools: dict[str, Tool] = {
        "chest_xray_tb_classifier": TBClassifierTool(mg, default_tb_onnx()),
        "chest_xray_lung_fields": LungFieldTool(mg),
        "chest_xray_patient_demographics": ChestXrayDemographicsTool(mg),
        "ct_kidney_tumor_segmentation": KidneySegmentationTool(kits, default_kidney_weights()),
        "ct_study_info": CTStudyInfoTool(kits),
    }
    return tools, mg, kits


def build_replay_registry(cache_path: str | Path) -> tuple[ToolRegistry, dict[str, ReplayTool]]:
    """Registry backed by saved tool outputs. Cheap tools run live; the two models build lazily on a miss."""
    mg = MontgomeryIndex(default_montgomery_dir())
    kits = KitsIndex(default_kits_dataset())
    store = json.loads(Path(cache_path).read_text())
    factories = {
        "chest_xray_tb_classifier": lambda: TBClassifierTool(mg, default_tb_onnx()),
        "chest_xray_lung_fields": lambda: LungFieldTool(mg),
        "chest_xray_patient_demographics": lambda: ChestXrayDemographicsTool(mg),
        "ct_kidney_tumor_segmentation": lambda: KidneySegmentationTool(kits, default_kidney_weights()),
        "ct_study_info": lambda: CTStudyInfoTool(kits),
    }
    specs = {
        "chest_xray_tb_classifier": TBClassifierTool, "chest_xray_lung_fields": LungFieldTool,
        "chest_xray_patient_demographics": ChestXrayDemographicsTool,
        "ct_kidney_tumor_segmentation": KidneySegmentationTool, "ct_study_info": CTStudyInfoTool,
    }
    replay = {n: ReplayTool(n, specs[n].description, specs[n].parameters, store.setdefault(n, {}), factories[n])
              for n in TOOL_ORDER}
    return ToolRegistry([replay[n] for n in TOOL_ORDER]), replay
