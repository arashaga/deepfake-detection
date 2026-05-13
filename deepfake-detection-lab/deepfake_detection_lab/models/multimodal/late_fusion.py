from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


def weighted_average_fusion(scores: dict[str, np.ndarray], weights: dict[str, float] | None = None) -> np.ndarray:
    if not scores:
        raise ValueError("scores must contain at least one modality")
    weights = weights or {name: 1.0 for name in scores}
    numerator = None
    total = 0.0
    for name, values in scores.items():
        weight = float(weights.get(name, 0.0))
        array = np.asarray(values, dtype=np.float64)
        numerator = array * weight if numerator is None else numerator + array * weight
        total += weight
    if total <= 0:
        raise ValueError("At least one fusion weight must be positive")
    return numerator / total


@dataclass
class LogisticStackingFusion:
    positive_label: str = "fake"

    def __post_init__(self) -> None:
        self.classifier = LogisticRegression(max_iter=1000, class_weight="balanced")

    def fit(self, modality_scores: dict[str, np.ndarray], labels: list[str]):
        features = _stack_scores(modality_scores)
        targets = np.asarray([1 if str(label).lower() == self.positive_label else 0 for label in labels])
        self.classifier.fit(features, targets)
        return self

    def predict_proba(self, modality_scores: dict[str, np.ndarray]) -> np.ndarray:
        return self.classifier.predict_proba(_stack_scores(modality_scores))[:, 1]


def _stack_scores(modality_scores: dict[str, np.ndarray]) -> np.ndarray:
    if not modality_scores:
        raise ValueError("modality_scores must not be empty")
    keys = sorted(modality_scores)
    arrays = [np.asarray(modality_scores[key], dtype=np.float64).reshape(-1, 1) for key in keys]
    lengths = {array.shape[0] for array in arrays}
    if len(lengths) != 1:
        raise ValueError("All modality score arrays must have the same length")
    return np.concatenate(arrays, axis=1)
