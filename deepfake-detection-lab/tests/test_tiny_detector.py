from pathlib import Path

import pandas as pd

from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset
from deepfake_detection_lab.models.image_baselines.tiny_statistical import TinyStatisticalDetector


def test_tiny_detector_scores_images(tmp_path: Path) -> None:
    manifest_path = ensure_tiny_dataset(tmp_path / "tiny_dataset")
    frame = pd.read_csv(manifest_path)
    train = frame[frame["split"] == "train"]
    test = frame[frame["split"] == "test"]
    detector = TinyStatisticalDetector.fit(
        [manifest_path.parent / path for path in train["path"]], train["label"].tolist()
    )

    scores = detector.predict_proba([manifest_path.parent / path for path in test["path"]])

    assert len(scores) == len(test)
    assert ((scores >= 0) & (scores <= 1)).all()
