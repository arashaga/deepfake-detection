from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class FrameSample:
    video_path: Path
    frame_path: Path
    frame_index: int
    timestamp_seconds: float


def sample_frame_indices(frame_count: int, num_frames: int) -> list[int]:
    if frame_count <= 0:
        return []
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if frame_count <= num_frames:
        return list(range(frame_count))
    step = (frame_count - 1) / float(num_frames - 1)
    return sorted({round(i * step) for i in range(num_frames)})


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    num_frames: int = 16,
    image_extension: str = "jpg",
) -> list[FrameSample]:
    import cv2

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    samples: list[FrameSample] = []

    for frame_index in sample_frame_indices(frame_count, num_frames):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            continue
        frame_path = output_dir / f"{video_path.stem}_frame_{frame_index:06d}.{image_extension}"
        cv2.imwrite(str(frame_path), frame)
        timestamp = frame_index / fps if fps > 0 else 0.0
        samples.append(FrameSample(video_path, frame_path, frame_index, timestamp))

    capture.release()
    return samples


def write_frame_manifest(samples: list[FrameSample], manifest_path: str | Path) -> Path:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "video_path": str(sample.video_path),
            "frame_path": str(sample.frame_path),
            "frame_index": sample.frame_index,
            "timestamp_seconds": sample.timestamp_seconds,
        }
        for sample in samples
    ]
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path
