"""Behaviour tests for the individual tools."""

import numpy as np
import pytest

from src.synthetic import make_clear_image, make_mask, make_nodule_image
from src.tools import ImageClassifierTool, MeasurementTool, ToolRegistry


def test_classifier_separates_nodule_from_clear(calibrated_classifier):
    clf = calibrated_classifier
    nodule = clf.predict(make_nodule_image(seed=42))
    clear = clf.predict(make_clear_image(seed=42))
    assert nodule["label"] == "nodule"
    assert clear["label"] == "clear"
    # Probabilities are a valid distribution.
    assert abs(sum(nodule["probabilities"].values()) - 1.0) < 1e-5
    assert 0.0 <= nodule["confidence"] <= 1.0


def test_classifier_call_returns_tool_result(calibrated_classifier):
    res = calibrated_classifier({"image": make_nodule_image(seed=1)})
    assert res.ok
    assert res.tool == "image_classifier"
    assert "label" in res.data


def test_classifier_missing_argument_is_an_error(calibrated_classifier):
    res = calibrated_classifier({})
    assert not res.ok
    assert "image" in res.error


def test_classifier_needs_two_labels():
    with pytest.raises(ValueError):
        ImageClassifierTool(labels=["only_one"])


def test_measure_reports_geometry_of_largest_component():
    tool = MeasurementTool()
    mask = make_mask(size=32, radius=5)
    out = tool.measure(mask)
    assert out["components"] == 1
    assert out["area"] == int((mask > 0).sum())
    # A radius 5 disc spans 11 pixels across at its widest.
    assert out["longest_axis"] == pytest.approx(11.0, abs=1.0)
    assert out["equivalent_diameter"] > 0.0
    bbox = out["bbox"]
    assert bbox["x1"] >= bbox["x0"] and bbox["y1"] >= bbox["y0"]


def test_measure_picks_the_bigger_of_two_blobs():
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[2:5, 2:5] = 1          # small 3x3 blob, area 9
    mask[20:30, 20:30] = 1      # big 10x10 blob, area 100
    out = MeasurementTool().measure(mask)
    assert out["components"] == 2
    assert out["area"] == 100


def test_measure_empty_mask():
    out = MeasurementTool().measure(np.zeros((10, 10), dtype=np.uint8))
    assert out["area"] == 0
    assert out["bbox"] is None


def test_measure_missing_argument_is_an_error():
    res = MeasurementTool()({})
    assert not res.ok


def test_registry_dispatch_and_unknown_tool(calibrated_classifier):
    reg = ToolRegistry()
    reg.register(calibrated_classifier)
    reg.register(MeasurementTool())
    assert reg.has("image_classifier")
    assert reg.has("measure_lesion")
    assert reg.names() == ["image_classifier", "measure_lesion"]
    bad = reg.run("does_not_exist", {})
    assert not bad.ok
    assert "unknown tool" in bad.error
