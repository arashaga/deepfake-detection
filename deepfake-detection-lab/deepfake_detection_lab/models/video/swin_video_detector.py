from __future__ import annotations


class SwinVideoDetector:
    """Thin extension point for Swin video transformer experiments."""

    def __init__(self, model_name: str = "MCG-NJU/videomae-base", device: str | None = None):
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForVideoClassification
        except ImportError as exc:
            raise ImportError("Install torch and transformers to use SwinVideoDetector.") from exc
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForVideoClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()
