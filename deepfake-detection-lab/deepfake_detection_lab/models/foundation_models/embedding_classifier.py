from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


@dataclass
class EmbeddingClassifier:
    """Small classifier head for frozen foundation-model embeddings."""

    positive_label: str = "fake"

    def __post_init__(self) -> None:
        self.pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        )

    def fit(self, embeddings: np.ndarray, labels: list[str] | np.ndarray):
        targets = np.asarray([1 if str(label).lower() == self.positive_label else 0 for label in labels])
        self.pipeline.fit(embeddings, targets)
        return self

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(embeddings)[:, 1]
