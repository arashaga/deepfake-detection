from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def ensure_tiny_dataset(root: str | Path = "examples/tiny_dataset", image_size: int = 96) -> Path:
    """Create a tiny synthetic image dataset for demos and smoke tests."""

    root = Path(root)
    image_root = root / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []

    for index in range(12):
        label = "fake" if index % 2 else "real"
        split = "train" if index < 8 else "test"
        file_name = f"{label}_{index:02d}.png"
        image = _make_image(label=label, index=index, size=image_size)
        image.save(image_root / file_name)
        rows.append({"path": f"images/{file_name}", "label": label, "split": split, "source": "synthetic"})

    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    readme = root / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Tiny Dataset\n\n"
            "Generated synthetic toy images for smoke tests. These files are not a real "
            "deepfake benchmark and must not be used for scientific claims.\n",
            encoding="utf-8",
        )
    return manifest


def _make_image(label: str, index: int, size: int) -> Image.Image:
    rng = np.random.default_rng(seed=1000 + index)
    base = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]

    if label == "real":
        base[..., 0] = np.clip(80 + xx * 0.7, 0, 255)
        base[..., 1] = np.clip(110 + yy * 0.5, 0, 255)
        base[..., 2] = 150
        noise = rng.normal(0, 5, size=base.shape)
    else:
        checker = ((xx // 8 + yy // 8) % 2) * 52
        base[..., 0] = np.clip(120 + checker, 0, 255)
        base[..., 1] = np.clip(80 + (xx % 12) * 8, 0, 255)
        base[..., 2] = np.clip(120 + (yy % 10) * 9, 0, 255)
        noise = rng.normal(0, 14, size=base.shape)

    array = np.clip(base + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(array)
    draw = ImageDraw.Draw(image)
    radius = size // 4
    center = (size // 2, size // 2)
    box = [center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius]
    outline = (245, 245, 245) if label == "real" else (20, 20, 20)
    draw.ellipse(box, outline=outline, width=3)
    if label == "fake":
        draw.line((box[0], box[1], box[2], box[3]), fill=(255, 255, 255), width=2)
        draw.line((box[0], box[3], box[2], box[1]), fill=(255, 255, 255), width=2)
    return image


if __name__ == "__main__":
    print(ensure_tiny_dataset())
