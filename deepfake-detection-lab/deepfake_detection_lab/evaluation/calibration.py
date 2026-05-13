from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


@dataclass(frozen=True)
class CalibrationReport:
    ece: float
    brier: float
    bins: pd.DataFrame


def reliability_bins(
    y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    true = np.asarray(y_true).astype(int)
    score = np.asarray(y_score).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        if high == 1:
            mask = (score >= low) & (score <= high)
        else:
            mask = (score >= low) & (score < high)
        if not mask.any():
            rows.append({"bin_low": low, "bin_high": high, "count": 0, "confidence": None, "accuracy": None})
            continue
        rows.append(
            {
                "bin_low": float(low),
                "bin_high": float(high),
                "count": int(mask.sum()),
                "confidence": float(score[mask].mean()),
                "accuracy": float(true[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray, n_bins: int = 10
) -> float:
    bins = reliability_bins(y_true, y_score, n_bins=n_bins)
    total = bins["count"].sum()
    if total == 0:
        return 0.0
    ece = 0.0
    for _, row in bins.dropna(subset=["confidence", "accuracy"]).iterrows():
        ece += (row["count"] / total) * abs(row["confidence"] - row["accuracy"])
    return float(ece)


def calibration_report(
    y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray, n_bins: int = 10
) -> CalibrationReport:
    bins = reliability_bins(y_true, y_score, n_bins=n_bins)
    return CalibrationReport(
        ece=expected_calibration_error(y_true, y_score, n_bins=n_bins),
        brier=float(brier_score_loss(y_true, y_score)),
        bins=bins,
    )


def temperature_scale_scores(scores: list[float] | np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    score = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    logits = np.log(score / (1 - score)) / temperature
    return 1 / (1 + np.exp(-logits))


def choose_threshold_for_recall(
    y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray, target_recall: float = 0.9
) -> float:
    true = np.asarray(y_true).astype(int)
    score = np.asarray(y_score).astype(float)
    thresholds = np.unique(score)
    best = 0.5
    for threshold in sorted(thresholds):
        predicted = score >= threshold
        positives = true == 1
        recall = ((predicted & positives).sum() / max(1, positives.sum())).item()
        if recall >= target_recall:
            best = float(threshold)
    return best
