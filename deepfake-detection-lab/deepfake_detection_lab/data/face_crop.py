from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class CropResult:
    image_path: Path
    crop_path: Path
    detected: bool
    box_xywh: tuple[int, int, int, int]


def crop_face(
    image_path: str | Path,
    output_path: str | Path,
    fallback: str = "center",
    padding: float = 0.25,
) -> CropResult:
    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(_cascade_path())
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(32, 32))

    detected = len(faces) > 0
    if detected:
        x, y, w, h = _largest_box(faces)
    elif fallback == "center":
        x, y, w, h = _center_box(image)
    elif fallback == "skip":
        return CropResult(image_path, output_path, False, (0, 0, 0, 0))
    else:
        raise ValueError("fallback must be 'center' or 'skip'")

    x, y, w, h = _pad_box((x, y, w, h), image.shape, padding)
    crop = image[y : y + h, x : x + w]
    cv2.imwrite(str(output_path), crop)
    return CropResult(image_path, output_path, detected, (x, y, w, h))


def _cascade_path() -> str:
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not Path(path).exists():
        raise FileNotFoundError("OpenCV face cascade not found")
    return path


def _largest_box(faces: np.ndarray) -> tuple[int, int, int, int]:
    x, y, w, h = max(faces, key=lambda box: int(box[2] * box[3]))
    return int(x), int(y), int(w), int(h)


def _center_box(image: np.ndarray) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    size = min(height, width)
    x = (width - size) // 2
    y = (height - size) // 2
    return x, y, size, size


def _pad_box(
    box: tuple[int, int, int, int], image_shape: tuple[int, ...], padding: float
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    height, width = image_shape[:2]
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(width, x + w + pad_x)
    y1 = min(height, y + h + pad_y)
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)
