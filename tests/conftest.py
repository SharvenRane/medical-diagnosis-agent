"""Shared pytest fixtures.

Building and calibrating the classifier once per session keeps the suite fast.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.synthetic import build_calibration_set
from src.tools import ImageClassifierTool, MeasurementTool, ToolRegistry


@pytest.fixture(scope="session")
def calibrated_classifier():
    samples, targets, labels = build_calibration_set()
    clf = ImageClassifierTool(labels=labels, seed=7)
    loss = clf.calibrate(samples, targets, epochs=80, lr=0.05)
    assert loss < 0.2, f"classifier failed to calibrate, loss={loss}"
    return clf


@pytest.fixture()
def registry(calibrated_classifier):
    reg = ToolRegistry()
    reg.register(calibrated_classifier)
    reg.register(MeasurementTool())
    return reg
