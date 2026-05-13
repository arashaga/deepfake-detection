from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import json

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression


def image_statistics(image_path: str | Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB").resize((96, 96))
    array = np.asarray(image).astype(np.float32) / 255.0
    channels_mean = array.mean(axis=(0, 1))
    channels_std = array.std(axis=(0, 1))
    center = array[24:72, 24:72]
    border = np.concatenate(
        [array[:12].reshape(-1, 3), array[-12:].reshape(-1, 3), array[:, :12].reshape(-1, 3), array[:, -12:].reshape(-1, 3)],
        axis=0,
    )
    contrast = center.mean(axis=(0, 1)) - border.mean(axis=0)
    high_frequency = np.abs(np.diff(array, axis=0)).mean(axis=(0, 1))
    return np.concatenate([channels_mean, channels_std, contrast, high_frequency]).astype(np.float32)


@dataclass
class TinyStatisticalDetector:
    """A fast toy detector for demos before downloading neural models."""

    classifier: LogisticRegression
    positive_label: str = "fake"

    @classmethod
    def fit(cls, image_paths: list[str | Path], labels: list[str], positive_label: str = "fake"):
        features = np.stack([image_statistics(path) for path in image_paths])
        targets = np.asarray([1 if str(label).lower() == positive_label else 0 for label in labels])
        classifier = LogisticRegression(max_iter=500, class_weight="balanced")
        classifier.fit(features, targets)
        return cls(classifier=classifier, positive_label=positive_label)

    def predict_proba(self, image_paths: list[str | Path]) -> np.ndarray:
        features = np.stack([image_statistics(path) for path in image_paths])
        return self.classifier.predict_proba(features)[:, 1]

    def save_metadata(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"positive_label": self.positive_label}, indent=2), encoding="utf-8")
        return path
