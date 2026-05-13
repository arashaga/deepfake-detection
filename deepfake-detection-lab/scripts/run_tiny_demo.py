from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset
from deepfake_detection_lab.evaluation.calibration import calibration_report
from deepfake_detection_lab.evaluation.metrics import binary_classification_report, confusion_matrix_frame
from deepfake_detection_lab.models.image_baselines.tiny_statistical import TinyStatisticalDetector


def main() -> None:
    manifest_path = ensure_tiny_dataset(PROJECT_ROOT / "examples" / "tiny_dataset")
    frame = pd.read_csv(manifest_path)
    train = frame[frame["split"] == "train"].copy()
    test = frame[frame["split"] == "test"].copy()
    train_paths = [manifest_path.parent / path for path in train["path"]]
    test_paths = [manifest_path.parent / path for path in test["path"]]
    detector = TinyStatisticalDetector.fit(train_paths, train["label"].tolist())
    scores = detector.predict_proba(test_paths)
    labels = [1 if label == "fake" else 0 for label in test["label"]]
    print(binary_classification_report(labels, scores).to_dict())
    print(confusion_matrix_frame(labels, scores))
    print({"ece": calibration_report(labels, scores).ece})


if __name__ == "__main__":
    main()
