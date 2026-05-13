from __future__ import annotations

from .timm_detector import TimmBinaryClassifier


def build_detector(pretrained: bool = True, device: str | None = None) -> TimmBinaryClassifier:
    return TimmBinaryClassifier("convnext_tiny", pretrained=pretrained, device=device)
