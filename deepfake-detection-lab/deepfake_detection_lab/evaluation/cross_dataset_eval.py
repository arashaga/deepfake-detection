from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from deepfake_detection_lab.data.dataset_registry import DatasetRecord
from deepfake_detection_lab.evaluation.metrics import binary_classification_report


class PathScoringModel(Protocol):
    def predict_proba(self, paths: list[str | Path]): ...


@dataclass(frozen=True)
class CrossDatasetResult:
    train_dataset: str
    test_dataset: str
    report: dict[str, float | None]
    predictions: pd.DataFrame


def evaluate_on_dataset(
    model: PathScoringModel,
    dataset: DatasetRecord,
    split: str | None = None,
    threshold: float = 0.5,
) -> CrossDatasetResult:
    frame = dataset.manifest()
    if split is not None:
        frame = frame[frame[dataset.split_column] == split].copy()
    paths = [dataset.resolve(path) for path in frame[dataset.path_column].astype(str)]
    labels = [1 if str(label).lower() == dataset.positive_label else 0 for label in frame[dataset.label_column]]
    scores = list(model.predict_proba(paths))
    predictions = frame.copy()
    predictions["score"] = scores
    predictions["binary_label"] = labels
    report = binary_classification_report(labels, scores, threshold=threshold).to_dict()
    return CrossDatasetResult(
        train_dataset="unknown",
        test_dataset=dataset.name,
        report=report,
        predictions=predictions,
    )


def cross_dataset_matrix(results: list[CrossDatasetResult]) -> pd.DataFrame:
    rows = []
    for result in results:
        row = {"train_dataset": result.train_dataset, "test_dataset": result.test_dataset}
        row.update(result.report)
        rows.append(row)
    return pd.DataFrame(rows)
