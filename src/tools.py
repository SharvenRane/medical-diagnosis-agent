"""Tools the agent can call.

There are two real tools here plus a small registry that the agent loop uses
to dispatch calls by name.

ImageClassifierTool wraps a tiny convolutional network. The network is real
PyTorch and runs on CPU. For reproducible offline tests we initialise it with a
deterministic seed and expose a calibration helper so the classifier can be
fit to a handful of synthetic prototypes without any download. The point is to
exercise a genuine forward pass and a genuine decision rule, not to ship a
clinically meaningful model.

MeasurementTool computes geometric measurements (area, bounding box, longest
axis) from a binary lesion mask using connected component analysis. This is the
kind of quantitative read a radiologist would want alongside a classifier
label.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage

from .types import ToolResult


# ---------------------------------------------------------------------------
# Image classifier
# ---------------------------------------------------------------------------


class TinyConvNet(nn.Module):
    """A small CNN that maps a single channel image to class logits.

    Global average pooling keeps it independent of the exact input size so the
    synthetic 32x32 patches used in tests flow through without reshaping.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        pooled = feats.mean(dim=(2, 3))
        return self.head(pooled)


def _to_tensor(image: np.ndarray) -> torch.Tensor:
    """Turn a HxW (or HxWx1) array into a 1x1xHxW float tensor in [0, 1]."""

    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D grayscale image, got shape {arr.shape}")
    amax = float(arr.max())
    if amax > 1.0:
        arr = arr / 255.0
    return torch.from_numpy(arr)[None, None, :, :]


class ImageClassifierTool:
    """Classifies a grayscale image patch into one of ``labels``.

    The model is deterministic given the seed. ``calibrate`` does a short
    supervised fit on supplied prototypes so the forward pass produces
    sensible, separable logits for the synthetic data used in tests. No
    pretrained weights and no network access are required.
    """

    name = "image_classifier"
    description = (
        "Classify a grayscale image patch into a diagnostic label and return "
        "per class probabilities."
    )

    def __init__(self, labels: List[str], seed: int = 0) -> None:
        if len(labels) < 2:
            raise ValueError("classifier needs at least two labels")
        self.labels = list(labels)
        self.seed = seed
        torch.manual_seed(seed)
        self.model = TinyConvNet(num_classes=len(labels))
        self.model.eval()

    def calibrate(
        self,
        samples: List[np.ndarray],
        targets: List[int],
        epochs: int = 60,
        lr: float = 0.05,
    ) -> float:
        """Fit the network to labelled prototypes. Returns final train loss."""

        if len(samples) != len(targets):
            raise ValueError("samples and targets must be the same length")
        x = torch.cat([_to_tensor(s) for s in samples], dim=0)
        y = torch.tensor(targets, dtype=torch.long)
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        self.model.train()
        last = float("nan")
        for _ in range(epochs):
            opt.zero_grad()
            logits = self.model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            last = float(loss.detach())
        self.model.eval()
        return last

    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        with torch.no_grad():
            logits = self.model(_to_tensor(image))
            probs = torch.softmax(logits, dim=1)[0]
        probs_np = probs.numpy()
        idx = int(np.argmax(probs_np))
        return {
            "label": self.labels[idx],
            "confidence": float(probs_np[idx]),
            "probabilities": {
                lab: float(p) for lab, p in zip(self.labels, probs_np)
            },
        }

    def __call__(self, args: Dict[str, Any]) -> ToolResult:
        image = args.get("image")
        if image is None:
            return ToolResult(self.name, ok=False, error="missing 'image' argument")
        try:
            data = self.predict(image)
        except Exception as exc:  # pragma: no cover - defensive
            return ToolResult(self.name, ok=False, error=str(exc))
        return ToolResult(self.name, ok=True, data=data)


# ---------------------------------------------------------------------------
# Measurement tool
# ---------------------------------------------------------------------------


class MeasurementTool:
    """Quantifies a binary lesion mask.

    Given a boolean or 0/1 mask it finds the largest connected component and
    reports its area in pixels, its bounding box, the longest axis length, and
    an equivalent circular diameter. These are deterministic geometric facts
    with no learned parameters.
    """

    name = "measure_lesion"
    description = (
        "Measure a binary lesion mask: pixel area, bounding box, longest axis "
        "and equivalent diameter of the largest connected region."
    )

    def measure(self, mask: np.ndarray) -> Dict[str, Any]:
        m = np.asarray(mask)
        binary = m > 0
        if binary.ndim != 2:
            raise ValueError(f"expected a 2D mask, got shape {binary.shape}")
        labeled, n = ndimage.label(binary)
        if n == 0:
            return {
                "area": 0,
                "bbox": None,
                "longest_axis": 0.0,
                "equivalent_diameter": 0.0,
                "components": 0,
            }
        # Pick the largest component.
        sizes = ndimage.sum(np.ones_like(labeled), labeled, index=range(1, n + 1))
        largest = int(np.argmax(sizes)) + 1
        comp = labeled == largest
        area = int(comp.sum())
        ys, xs = np.nonzero(comp)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        height = (y1 - y0) + 1
        width = (x1 - x0) + 1
        longest_axis = float(max(height, width))
        equivalent_diameter = float(2.0 * np.sqrt(area / np.pi))
        return {
            "area": area,
            "bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
            "height": height,
            "width": width,
            "longest_axis": longest_axis,
            "equivalent_diameter": equivalent_diameter,
            "components": int(n),
        }

    def __call__(self, args: Dict[str, Any]) -> ToolResult:
        mask = args.get("mask")
        if mask is None:
            return ToolResult(self.name, ok=False, error="missing 'mask' argument")
        try:
            data = self.measure(mask)
        except Exception as exc:  # pragma: no cover - defensive
            return ToolResult(self.name, ok=False, error=str(exc))
        return ToolResult(self.name, ok=True, data=data)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class ToolRegistry:
    """Holds tools by name and dispatches calls."""

    def __init__(self) -> None:
        self._tools: Dict[str, Callable[[Dict[str, Any]], ToolResult]] = {}

    def register(self, tool: Any) -> None:
        if not hasattr(tool, "name"):
            raise ValueError("tool must expose a 'name' attribute")
        self._tools[tool.name] = tool

    def names(self) -> List[str]:
        return sorted(self._tools)

    def has(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> Any:
        return self._tools[name]

    def run(self, name: str, args: Dict[str, Any]) -> ToolResult:
        if name not in self._tools:
            return ToolResult(name, ok=False, error=f"unknown tool '{name}'")
        return self._tools[name](args)

    def describe(self) -> Dict[str, str]:
        return {
            name: getattr(tool, "description", "")
            for name, tool in self._tools.items()
        }
