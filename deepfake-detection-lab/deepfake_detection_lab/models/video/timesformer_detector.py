from __future__ import annotations


class TimeSformerDetector:
    """Thin extension point for video transformer experiments."""

    def __init__(self, model_name: str = "facebook/timesformer-base-finetuned-k400", device: str | None = None):
        try:
            import torch
            from transformers import AutoImageProcessor, TimesformerForVideoClassification
        except ImportError as exc:
            raise ImportError("Install torch and transformers to use TimeSformerDetector.") from exc
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = TimesformerForVideoClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()
