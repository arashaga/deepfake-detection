from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deepfake_detection_lab.models.foundation_models.embedding_classifier import EmbeddingClassifier


def _require_audio_stack():
    try:
        import torch
        import torchaudio
        from transformers import AutoFeatureExtractor, AutoModel
    except ImportError as exc:
        raise ImportError("Install torch, torchaudio, and transformers for audio baselines.") from exc
    return torch, torchaudio, AutoFeatureExtractor, AutoModel


@dataclass
class AudioEmbeddingClassifier:
    model_name: str = "facebook/wav2vec2-base-960h"
    target_sample_rate: int = 16_000
    device: str | None = None
    positive_label: str = "fake"

    def __post_init__(self) -> None:
        torch, torchaudio, AutoFeatureExtractor, AutoModel = _require_audio_stack()
        self._torch = torch
        self._torchaudio = torchaudio
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extractor = AutoFeatureExtractor.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        self.classifier = EmbeddingClassifier(positive_label=self.positive_label)

    def embed_audio(self, wav_paths: list[str | Path]) -> np.ndarray:
        embeddings: list[np.ndarray] = []
        with self._torch.no_grad():
            for wav_path in wav_paths:
                waveform, sample_rate = self._torchaudio.load(str(wav_path))
                waveform = waveform.mean(dim=0)
                if sample_rate != self.target_sample_rate:
                    waveform = self._torchaudio.functional.resample(
                        waveform, sample_rate, self.target_sample_rate
                    )
                inputs = self.extractor(
                    waveform.numpy(), sampling_rate=self.target_sample_rate, return_tensors="pt"
                ).to(self.device)
                outputs = self.model(**inputs)
                pooled = outputs.last_hidden_state.mean(dim=1)
                embeddings.append(pooled.detach().cpu().numpy()[0])
        return np.stack(embeddings)

    def fit(self, wav_paths: list[str | Path], labels: list[str]):
        self.classifier.fit(self.embed_audio(wav_paths), labels)
        return self

    def predict_proba(self, wav_paths: list[str | Path]) -> np.ndarray:
        return self.classifier.predict_proba(self.embed_audio(wav_paths))
