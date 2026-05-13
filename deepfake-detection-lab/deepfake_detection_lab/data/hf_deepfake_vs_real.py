from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import random
from typing import Any

import pandas as pd
from tqdm.auto import tqdm


HF_REPO_ID = "prithivMLmods/Deepfake-vs-Real-60K"
ZIP_FILENAME = "deepfake-vs-real-60k.zip"
DEFAULT_IMAGES_PER_LABEL = 300
LABELS = ("real", "fake")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class ArchiveSelection:
    archive_path: str
    label: str
    split: str
    relative_path: str


def prepare_deepfake_vs_real_60k_subset(
    root: str | Path = "data/external/deepfake_vs_real_60k_sample",
    images_per_label: int = DEFAULT_IMAGES_PER_LABEL,
    seed: int = 42,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    force: bool = False,
) -> Path:
    """Extract a balanced toy subset from the Hugging Face ZIP archive."""

    root = Path(root)
    manifest_path = root / "manifest.csv"
    if manifest_path.exists() and not force:
        _validate_existing_manifest(manifest_path, images_per_label)
        return manifest_path

    hf_hub_url, get_token, remote_zip = _require_download_stack()
    token = get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else None
    url = hf_hub_url(repo_id=HF_REPO_ID, filename=ZIP_FILENAME, repo_type="dataset")

    root.mkdir(parents=True, exist_ok=True)
    with remote_zip(url, headers=headers) as archive:
        entries_by_label = _archive_entries_by_label(archive.infolist())
        selections = _select_entries(
            entries_by_label=entries_by_label,
            images_per_label=images_per_label,
            seed=seed,
            train_fraction=train_fraction,
            val_fraction=val_fraction,
        )
        _extract_selections(archive, root, selections, force=force)

    frame = pd.DataFrame(
        [
            {
                "path": selection.relative_path,
                "label": selection.label,
                "split": selection.split,
                "source": HF_REPO_ID,
                "archive_path": selection.archive_path,
            }
            for selection in selections
        ]
    )
    frame.to_csv(manifest_path, index=False)
    _write_readme(root, images_per_label)
    return manifest_path


def _require_download_stack() -> tuple[Any, Any, Any]:
    try:
        from huggingface_hub import get_token, hf_hub_url
        from remotezip import RemoteZip
    except ImportError as exc:
        raise ImportError(
            "Install the dataset download helpers with `python -m pip install -r requirements.txt` "
            "before preparing the Hugging Face sample."
        ) from exc
    return hf_hub_url, get_token, RemoteZip


def _validate_existing_manifest(manifest_path: Path, images_per_label: int) -> None:
    frame = pd.read_csv(manifest_path)
    counts = frame.groupby("label").size().to_dict()
    missing_counts = [label for label in LABELS if counts.get(label, 0) < images_per_label]
    if missing_counts:
        raise ValueError(
            f"Existing manifest at {manifest_path} has fewer than {images_per_label} "
            f"images for: {', '.join(missing_counts)}. Use force=True or a new root."
        )

    root = manifest_path.parent
    missing_paths = [path for path in frame["path"].astype(str) if not (root / path).exists()]
    if missing_paths:
        preview = ", ".join(missing_paths[:3])
        raise FileNotFoundError(
            f"Existing manifest at {manifest_path} points to missing files: {preview}"
        )


def _archive_entries_by_label(archive_infos: list[Any]) -> dict[str, list[str]]:
    entries_by_label = {label: [] for label in LABELS}
    for archive_info in archive_infos:
        if archive_info.is_dir():
            continue
        archive_path = archive_info.filename
        suffix = PurePosixPath(archive_path).suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            continue
        label = _label_from_archive_path(archive_path)
        if label is not None:
            entries_by_label[label].append(archive_path)
    return entries_by_label


def _label_from_archive_path(archive_path: str) -> str | None:
    for part in PurePosixPath(archive_path).parts:
        lowered = part.casefold()
        if lowered in LABELS:
            return lowered
    return None


def _select_entries(
    entries_by_label: dict[str, list[str]],
    images_per_label: int,
    seed: int,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> list[ArchiveSelection]:
    _validate_split_settings(images_per_label, train_fraction, val_fraction)
    selections: list[ArchiveSelection] = []

    for label_index, label in enumerate(LABELS):
        candidates = sorted(entries_by_label.get(label, []))
        if len(candidates) < images_per_label:
            raise ValueError(
                f"Requested {images_per_label} {label} images, but only found {len(candidates)}."
            )

        label_seed = seed + label_index * 100_003
        selected_paths = random.Random(label_seed).sample(candidates, images_per_label)
        random.Random(label_seed + 1).shuffle(selected_paths)
        split_names = _split_names(images_per_label, train_fraction, val_fraction)

        for item_index, archive_path in enumerate(selected_paths):
            suffix = PurePosixPath(archive_path).suffix.lower() or ".jpg"
            relative_path = Path("images") / label / f"{label}_{item_index:05d}{suffix}"
            selections.append(
                ArchiveSelection(
                    archive_path=archive_path,
                    label=label,
                    split=split_names[item_index],
                    relative_path=relative_path.as_posix(),
                )
            )

    return selections


def _validate_split_settings(
    images_per_label: int, train_fraction: float, val_fraction: float
) -> None:
    if images_per_label < 3:
        raise ValueError("Use at least 3 images per label so train, val, and test are represented.")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1.")
    if train_fraction + val_fraction >= 1:
        raise ValueError("train_fraction + val_fraction must leave room for a test split.")


def _split_names(item_count: int, train_fraction: float, val_fraction: float) -> list[str]:
    train_count = max(1, min(int(item_count * train_fraction), item_count - 2))
    val_count = max(1, min(int(item_count * val_fraction), item_count - train_count - 1))
    test_count = item_count - train_count - val_count
    return ["train"] * train_count + ["val"] * val_count + ["test"] * test_count


def _extract_selections(
    archive: Any, root: Path, selections: list[ArchiveSelection], force: bool = False
) -> None:
    for selection in tqdm(selections, desc="Extracting Hugging Face sample", unit="image"):
        target_path = root / selection.relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists() and not force:
            continue
        target_path.write_bytes(archive.read(selection.archive_path))


def _write_readme(root: Path, images_per_label: int) -> None:
    readme_path = root / "README.md"
    if readme_path.exists():
        return
    readme_path.write_text(
        "# Deepfake vs Real 60K Sample\n\n"
        f"Balanced local sample extracted from `{HF_REPO_ID}` with "
        f"{images_per_label} images per label. The upstream dataset is hosted as a "
        "large ZIP archive, so this folder contains only the manifest-selected subset.\n\n"
        "Check the upstream Hugging Face dataset page for terms before sharing or "
        "redistributing these files.\n",
        encoding="utf-8",
    )