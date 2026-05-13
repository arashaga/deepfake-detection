from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image


def _require_torch_stack():
    try:
        import timm
        import torch
        from torchvision import transforms
    except ImportError as exc:
        raise ImportError(
            "Install the ML dependencies with `python -m pip install -r requirements.txt` "
            "before using TimmBinaryClassifier."
        ) from exc
    return timm, torch, transforms


@dataclass
class TimmBinaryClassifier:
    architecture: str = "efficientnet_b0"
    pretrained: bool = True
    image_size: int = 224
    device: str | None = None

    def __post_init__(self) -> None:
        timm, torch, transforms = _require_torch_stack()
        self._torch = torch
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(
            self.architecture,
            pretrained=self.pretrained,
            num_classes=1,
        ).to(self.device)
        self.model.eval()
        data_config = timm.data.resolve_model_data_config(self.model)
        self.transform = timm.data.create_transform(**data_config, is_training=False)
        self.fallback_transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def predict_proba(self, image_paths: Iterable[str | Path], batch_size: int = 8) -> list[float]:
        torch = self._torch
        paths = list(image_paths)
        scores: list[float] = []
        with torch.no_grad():
            for offset in range(0, len(paths), batch_size):
                batch_paths = paths[offset : offset + batch_size]
                images = [self.transform(Image.open(path).convert("RGB")) for path in batch_paths]
                batch = torch.stack(images).to(self.device)
                logits = self.model(batch).flatten()
                scores.extend(torch.sigmoid(logits).detach().cpu().tolist())
        return scores

    def save_checkpoint(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._torch.save(
            {
                "architecture": self.architecture,
                "image_size": self.image_size,
                "state_dict": self.model.state_dict(),
            },
            path,
        )
        return path

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str | None = None):
        _, torch, _ = _require_torch_stack()
        checkpoint = torch.load(path, map_location=device or "cpu")
        detector = cls(
            architecture=checkpoint["architecture"],
            pretrained=False,
            image_size=checkpoint.get("image_size", 224),
            device=device,
        )
        detector.model.load_state_dict(checkpoint["state_dict"])
        detector.model.eval()
        return detector


def create_efficientnet_b0(pretrained: bool = True, device: str | None = None) -> TimmBinaryClassifier:
    return TimmBinaryClassifier("efficientnet_b0", pretrained=pretrained, device=device)


def create_convnext_tiny(pretrained: bool = True, device: str | None = None) -> TimmBinaryClassifier:
    return TimmBinaryClassifier("convnext_tiny", pretrained=pretrained, device=device)
