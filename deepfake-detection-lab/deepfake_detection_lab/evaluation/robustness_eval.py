from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import pandas as pd
from PIL import Image

from deepfake_detection_lab.data.transforms import RobustnessTransform, default_robustness_suite
from deepfake_detection_lab.evaluation.metrics import binary_classification_report


class ImageScoringModel(Protocol):
    def predict_proba(self, image_paths: list[str | Path]): ...


def run_image_robustness_eval(
    model: ImageScoringModel,
    image_paths: list[str | Path],
    labels: list[int],
    suite: list[RobustnessTransform] | None = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    suite = suite or default_robustness_suite()
    rows: list[dict[str, float | str | None]] = []

    clean_scores = list(model.predict_proba(image_paths))
    clean = binary_classification_report(labels, clean_scores, threshold=threshold).to_dict()
    rows.append({"transform": "clean", "severity": 0, **clean})

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        for transform in suite:
            transformed_paths: list[Path] = []
            for index, image_path in enumerate(image_paths):
                image = Image.open(image_path).convert("RGB")
                output_path = temp_path / f"{transform.name}_{transform.severity}_{index}.png"
                transform.apply(image).save(output_path)
                transformed_paths.append(output_path)
            scores = list(model.predict_proba(transformed_paths))
            report = binary_classification_report(labels, scores, threshold=threshold).to_dict()
            rows.append({"transform": transform.name, "severity": transform.severity, **report})
    return pd.DataFrame(rows)
