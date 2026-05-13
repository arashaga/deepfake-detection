from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter


def pil_to_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def resize_image(image: Image.Image, size: int = 224) -> Image.Image:
    return pil_to_rgb(image).resize((size, size), Image.BICUBIC)


def jpeg_compress(image: Image.Image, quality: int = 60) -> Image.Image:
    buffer = BytesIO()
    pil_to_rgb(image).save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def gaussian_blur(image: Image.Image, radius: float = 1.5) -> Image.Image:
    return pil_to_rgb(image).filter(ImageFilter.GaussianBlur(radius=radius))


def gaussian_noise(image: Image.Image, sigma: float = 8.0, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    array = np.asarray(pil_to_rgb(image)).astype(np.float32)
    noise = rng.normal(0, sigma, size=array.shape)
    return Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8))


def downscale_upscale(image: Image.Image, factor: float = 0.5) -> Image.Image:
    image = pil_to_rgb(image)
    width, height = image.size
    small = image.resize((max(1, int(width * factor)), max(1, int(height * factor))), Image.BICUBIC)
    return small.resize((width, height), Image.BICUBIC)


def cv2_reencode_frame(frame_bgr: np.ndarray, extension: str = ".jpg", quality: int = 55) -> np.ndarray:
    import cv2

    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if extension.lower() in {".jpg", ".jpeg"} else []
    ok, encoded = cv2.imencode(extension, frame_bgr, params)
    if not ok:
        raise ValueError("Could not encode frame")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("Could not decode re-encoded frame")
    return decoded


@dataclass(frozen=True)
class RobustnessTransform:
    name: str
    severity: float

    def apply(self, image: Image.Image) -> Image.Image:
        if self.name == "jpeg":
            return jpeg_compress(image, quality=max(10, int(95 - self.severity * 20)))
        if self.name == "blur":
            return gaussian_blur(image, radius=max(0.1, self.severity))
        if self.name == "noise":
            return gaussian_noise(image, sigma=self.severity * 4)
        if self.name == "resize":
            return downscale_upscale(image, factor=max(0.15, 1.0 / (1.0 + self.severity)))
        raise ValueError(f"Unknown robustness transform: {self.name}")


def default_robustness_suite() -> list[RobustnessTransform]:
    return [
        RobustnessTransform("jpeg", 1),
        RobustnessTransform("jpeg", 3),
        RobustnessTransform("blur", 1),
        RobustnessTransform("blur", 2),
        RobustnessTransform("noise", 1),
        RobustnessTransform("noise", 3),
        RobustnessTransform("resize", 1),
        RobustnessTransform("resize", 3),
    ]
