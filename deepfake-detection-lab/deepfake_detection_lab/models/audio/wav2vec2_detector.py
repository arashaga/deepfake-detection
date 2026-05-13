from __future__ import annotations

from .audio_embedding_classifier import AudioEmbeddingClassifier


def build_detector(device: str | None = None) -> AudioEmbeddingClassifier:
    return AudioEmbeddingClassifier("facebook/wav2vec2-base-960h", device=device)
