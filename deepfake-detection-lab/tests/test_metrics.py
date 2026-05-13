import numpy as np

from deepfake_detection_lab.evaluation.calibration import (
    calibration_report,
    temperature_scale_scores,
)
from deepfake_detection_lab.evaluation.metrics import (
    binary_classification_report,
    bootstrap_metric_intervals,
    confusion_matrix_frame,
)


def test_binary_metrics_and_confusion_matrix() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.3, 0.7, 0.9])
    report = binary_classification_report(y_true, y_score)
    matrix = confusion_matrix_frame(y_true, y_score)

    assert report.accuracy == 1.0
    assert report.roc_auc == 1.0
    assert matrix.loc["actual_fake", "pred_fake"] == 2


def test_bootstrap_and_calibration() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.2, 0.4, 0.6, 0.8])

    intervals = bootstrap_metric_intervals(y_true, y_score, n_bootstraps=5)
    report = calibration_report(y_true, y_score, n_bins=2)
    scaled = temperature_scale_scores(y_score, temperature=2.0)

    assert "accuracy" in set(intervals["metric"])
    assert report.ece >= 0
    assert scaled.shape == y_score.shape
