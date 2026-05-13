from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image


def occlusion_sensitivity(
    image_path: str | Path,
    score_fn: Callable[[list[str | Path]], list[float]],
    patch_size: int = 24,
    stride: int = 12,
) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    baseline = float(score_fn([image_path])[0])
    heatmap = np.zeros((height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)

    import tempfile

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        for y in range(0, height, stride):
            for x in range(0, width, stride):
                occluded = image.copy()
                patch = Image.new("RGB", (patch_size, patch_size), color=(127, 127, 127))
                occluded.paste(patch, (x, y))
                output_path = temp_path / f"occ_{x}_{y}.png"
                occluded.save(output_path)
                score = float(score_fn([output_path])[0])
                delta = baseline - score
                y1 = min(height, y + patch_size)
                x1 = min(width, x + patch_size)
                heatmap[y:y1, x:x1] += delta
                counts[y:y1, x:x1] += 1

    counts[counts == 0] = 1
    heatmap = heatmap / counts
    return normalize_heatmap(heatmap)


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    heatmap = heatmap.astype(np.float32)
    heatmap = heatmap - float(heatmap.min())
    denominator = float(heatmap.max())
    if denominator > 0:
        heatmap = heatmap / denominator
    return heatmap


def overlay_heatmap(
    image_path: str | Path,
    heatmap: np.ndarray,
    output_path: str | Path,
    alpha: float = 0.45,
) -> Path:
    import cv2

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(Image.open(image_path).convert("RGB"))
    resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    colored = cv2.applyColorMap((resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = np.clip((1 - alpha) * image + alpha * colored, 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(output_path)
    return output_path


class GradCAM:
    """Minimal Grad-CAM wrapper for PyTorch image classifiers."""

    def __init__(self, model, target_layer):
        try:
            import torch
        except ImportError as exc:
            raise ImportError("Install torch before using GradCAM.") from exc
        self.torch = torch
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        score = logits.flatten()[0]
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).relu()
        cam = cam.squeeze().detach().cpu().numpy()
        return normalize_heatmap(cam)
