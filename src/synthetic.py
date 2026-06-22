"""Synthetic image and mask generators for tests and the demo.

Everything here is deterministic given a seed and tiny enough to run instantly
on CPU. The two image classes are visually separable: a "nodule" patch has a
bright blob in the centre, a "clear" patch is mostly flat low intensity texture.
That separation is what lets the tiny classifier calibrate in a fraction of a
second without any pretrained weights.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def make_nodule_image(size: int = 32, seed: int = 0) -> np.ndarray:
    """A patch with a bright Gaussian blob in the middle."""

    rng = np.random.default_rng(seed)
    img = rng.normal(0.15, 0.03, size=(size, size)).astype(np.float32)
    cy, cx = size / 2.0, size / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    radius = size * 0.18
    blob = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * radius ** 2)))
    img = img + 0.8 * blob.astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def make_clear_image(size: int = 32, seed: int = 0) -> np.ndarray:
    """A flat low intensity patch with mild noise and no blob."""

    rng = np.random.default_rng(1000 + seed)
    img = rng.normal(0.15, 0.04, size=(size, size)).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def make_mask(size: int = 32, radius: int = 5, seed: int = 0) -> np.ndarray:
    """A binary mask with one filled circular lesion of the given radius."""

    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius ** 2
    return mask.astype(np.uint8)


def build_calibration_set(
    size: int = 32, per_class: int = 8
) -> Tuple[List[np.ndarray], List[int], List[str]]:
    """Build a small labelled set: class 0 = clear, class 1 = nodule."""

    labels = ["clear", "nodule"]
    samples: List[np.ndarray] = []
    targets: List[int] = []
    for i in range(per_class):
        samples.append(make_clear_image(size=size, seed=i))
        targets.append(0)
        samples.append(make_nodule_image(size=size, seed=i))
        targets.append(1)
    return samples, targets, labels
