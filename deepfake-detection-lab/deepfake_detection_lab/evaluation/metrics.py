from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn import metrics as sk_metrics


@dataclass(frozen=True)
class BinaryMetricReport:
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    average_precision: float | None
    eer: float | None
    threshold: float

    def to_dict(self) -> dict[str, float | None]:
        return self.__dict__.copy()


def binary_classification_report(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    threshold: float = 0.5,
) -> BinaryMetricReport:
    true = np.asarray(y_true).astype(int)
    score = np.asarray(y_score).astype(float)
    pred = (score >= threshold).astype(int)
    roc_auc = _safe_metric(lambda: sk_metrics.roc_auc_score(true, score))
    average_precision = _safe_metric(lambda: sk_metrics.average_precision_score(true, score))
    return BinaryMetricReport(
        accuracy=float(sk_metrics.accuracy_score(true, pred)),
        balanced_accuracy=float(sk_metrics.balanced_accuracy_score(true, pred)),
        precision=float(sk_metrics.precision_score(true, pred, zero_division=0)),
        recall=float(sk_metrics.recall_score(true, pred, zero_division=0)),
        f1=float(sk_metrics.f1_score(true, pred, zero_division=0)),
        roc_auc=roc_auc,
        average_precision=average_precision,
        eer=equal_error_rate(true, score),
        threshold=threshold,
    )


def confusion_matrix_frame(
    y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray, threshold: float = 0.5
) -> pd.DataFrame:
    true = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_score).astype(float) >= threshold).astype(int)
    matrix = sk_metrics.confusion_matrix(true, pred, labels=[0, 1])
    return pd.DataFrame(matrix, index=["actual_real", "actual_fake"], columns=["pred_real", "pred_fake"])


def equal_error_rate(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = sk_metrics.roc_curve(y_true, y_score)
    fnr = 1 - tpr
    index = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[index] + fnr[index]) / 2)


def bootstrap_metric_intervals(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    n_bootstraps: int = 500,
    seed: int = 7,
    threshold: float = 0.5,
) -> pd.DataFrame:
    true = np.asarray(y_true).astype(int)
    score = np.asarray(y_score).astype(float)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | None]] = []
    for _ in range(n_bootstraps):
        indices = rng.integers(0, len(true), len(true))
        report = binary_classification_report(true[indices], score[indices], threshold=threshold)
        rows.append(report.to_dict())
    frame = pd.DataFrame(rows)
    return pd.DataFrame(
        {
            "metric": frame.columns,
            "mean": [frame[column].mean() for column in frame.columns],
            "lower": [frame[column].quantile(0.025) for column in frame.columns],
            "upper": [frame[column].quantile(0.975) for column in frame.columns],
        }
    )


def _safe_metric(callback):
    try:
        value = callback()
    except ValueError:
        return None
    return float(value)
