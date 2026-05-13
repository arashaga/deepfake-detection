from pathlib import Path

import pandas as pd

from deepfake_detection_lab.data.dataset_registry import DatasetRecord, audit_manifest
from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset


def test_ensure_tiny_dataset_creates_manifest_and_images(tmp_path: Path) -> None:
    manifest_path = ensure_tiny_dataset(tmp_path / "tiny_dataset")
    frame = pd.read_csv(manifest_path)

    assert len(frame) == 12
    assert set(frame["label"]) == {"real", "fake"}
    assert set(frame["split"]) == {"train", "test"}
    assert all((manifest_path.parent / path).exists() for path in frame["path"])


def test_audit_manifest_marks_existing_paths(tmp_path: Path) -> None:
    manifest_path = ensure_tiny_dataset(tmp_path / "examples" / "tiny_dataset")
    record = DatasetRecord(
        name="tiny",
        task="image_binary_classification",
        modalities=("image",),
        root=manifest_path.parent,
        manifest_path="manifest.csv",
    )
    audit = audit_manifest(record)

    assert audit["exists"].all()
    assert set(audit["binary_label"]) == {0, 1}
