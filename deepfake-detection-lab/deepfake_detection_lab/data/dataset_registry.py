from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


@dataclass(frozen=True)
class DatasetRecord:
    """Metadata needed to audit or benchmark a deepfake dataset."""

    name: str
    task: str
    modalities: tuple[str, ...]
    manifest_path: Path
    root: Path = Path(".")
    path_column: str = "path"
    label_column: str = "label"
    split_column: str = "split"
    positive_label: str = "fake"
    license_note: str = "Check the original dataset terms before use."
    citation: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)

    def manifest(self) -> pd.DataFrame:
        manifest_path = self.resolve(self.manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        frame = pd.read_csv(manifest_path)
        missing = {self.path_column, self.label_column} - set(frame.columns)
        if missing:
            raise ValueError(f"Manifest {manifest_path} is missing columns: {sorted(missing)}")
        if self.split_column not in frame.columns:
            frame[self.split_column] = "unspecified"
        return frame

    def resolve(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def media_paths(self) -> list[Path]:
        frame = self.manifest()
        return [self.resolve(path) for path in frame[self.path_column].astype(str)]

    def label_array(self) -> list[int]:
        frame = self.manifest()
        return [1 if str(label).lower() == self.positive_label.lower() else 0 for label in frame[self.label_column]]


class DatasetRegistry:
    """Small registry for reproducible dataset lookup in notebooks and scripts."""

    def __init__(self) -> None:
        self._records: dict[str, DatasetRecord] = {}

    def register(self, record: DatasetRecord) -> None:
        if record.name in self._records:
            raise ValueError(f"Dataset already registered: {record.name}")
        self._records[record.name] = record

    def get(self, name: str) -> DatasetRecord:
        try:
            return self._records[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._records)) or "none"
            raise KeyError(f"Unknown dataset '{name}'. Available datasets: {available}") from exc

    def names(self) -> list[str]:
        return sorted(self._records)

    def records(self) -> list[DatasetRecord]:
        return [self._records[name] for name in self.names()]

    def update(self, records: Iterable[DatasetRecord]) -> None:
        for record in records:
            self.register(record)


def default_registry(project_root: str | Path = ".") -> DatasetRegistry:
    root = Path(project_root)
    registry = DatasetRegistry()
    registry.register(
        DatasetRecord(
            name="tiny_demo",
            task="image_binary_classification",
            modalities=("image",),
            manifest_path=Path("examples/tiny_dataset/manifest.csv"),
            root=root,
            license_note="Synthetic toy data generated locally for smoke tests only.",
            citation=None,
        )
    )
    registry.update(real_dataset_templates(root))
    return registry


def real_dataset_templates(project_root: Path) -> list[DatasetRecord]:
    external = project_root / "data" / "external"
    return [
        DatasetRecord(
            name="deepfake_vs_real_60k_sample",
            task="image_binary_classification",
            modalities=("image",),
            manifest_path=external / "deepfake_vs_real_60k_sample" / "manifest.csv",
            root=external / "deepfake_vs_real_60k_sample",
            license_note="Check the Hugging Face dataset terms before use or redistribution.",
            citation="prithivMLmods/Deepfake-vs-Real-60K",
            metadata={"source": "https://huggingface.co/datasets/prithivMLmods/Deepfake-vs-Real-60K"},
        ),
        DatasetRecord(
            name="faceforensicspp",
            task="image_video_binary_classification",
            modalities=("image", "video"),
            manifest_path=external / "faceforensicspp_manifest.csv",
            root=project_root,
            license_note="Register and follow FaceForensics++ terms before use.",
            citation="FaceForensics++",
        ),
        DatasetRecord(
            name="dfdc",
            task="video_binary_classification",
            modalities=("video", "audio"),
            manifest_path=external / "dfdc_manifest.csv",
            root=project_root,
            license_note="Use only under the DFDC dataset terms.",
            citation="Deepfake Detection Challenge Dataset",
        ),
        DatasetRecord(
            name="celebdf",
            task="video_binary_classification",
            modalities=("video", "audio"),
            manifest_path=external / "celebdf_manifest.csv",
            root=project_root,
            license_note="Use only under Celeb-DF terms and access rules.",
            citation="Celeb-DF",
        ),
        DatasetRecord(
            name="fakeavceleb",
            task="audio_video_binary_classification",
            modalities=("video", "audio"),
            manifest_path=external / "fakeavceleb_manifest.csv",
            root=project_root,
            license_note="Use only under FakeAVCeleb terms and access rules.",
            citation="FakeAVCeleb",
        ),
    ]


def audit_manifest(record: DatasetRecord) -> pd.DataFrame:
    frame = record.manifest().copy()
    frame["resolved_path"] = [str(record.resolve(path)) for path in frame[record.path_column].astype(str)]
    frame["exists"] = [Path(path).exists() for path in frame["resolved_path"]]
    frame["binary_label"] = record.label_array()
    return frame
