from __future__ import annotations

from .timm_detector import TimmBinaryClassifier


def build_detector(pretrained: bool = True, device: str | None = None) -> TimmBinaryClassifier:
    return TimmBinaryClassifier("efficientnet_b0", pretrained=pretrained, device=device)
