from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .embedding_classifier import EmbeddingClassifier


def _require_transformers():
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as exc:
        raise ImportError("Install transformers and torch before using DINOv2Detector.") from exc
    return torch, AutoImageProcessor, AutoModel


@dataclass
class DINOv2Detector:
    model_name: str = "facebook/dinov2-base"
    device: str | None = None
    positive_label: str = "fake"

    def __post_init__(self) -> None:
        torch, AutoImageProcessor, AutoModel = _require_transformers()
        self._torch = torch
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        self.classifier = EmbeddingClassifier(positive_label=self.positive_label)

    def embed_images(self, image_paths: list[str | Path], batch_size: int = 8) -> np.ndarray:
        embeddings: list[np.ndarray] = []
        with self._torch.no_grad():
            for offset in range(0, len(image_paths), batch_size):
                paths = image_paths[offset : offset + batch_size]
                images = [Image.open(path).convert("RGB") for path in paths]
                inputs = self.processor(images=images, return_tensors="pt").to(self.device)
                outputs = self.model(**inputs)
                cls_embedding = outputs.last_hidden_state[:, 0, :]
                embeddings.append(cls_embedding.detach().cpu().numpy())
        return np.concatenate(embeddings, axis=0)

    def fit(self, image_paths: list[str | Path], labels: list[str]):
        self.classifier.fit(self.embed_images(image_paths), labels)
        return self

    def predict_proba(self, image_paths: list[str | Path]) -> np.ndarray:
        return self.classifier.predict_proba(self.embed_images(image_paths))
