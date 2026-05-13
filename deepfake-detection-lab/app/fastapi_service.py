from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import pandas as pd
from fastapi import FastAPI, File, UploadFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset
from deepfake_detection_lab.models.image_baselines.tiny_statistical import TinyStatisticalDetector


app = FastAPI(title="Deepfake Detection Lab API", version="0.1.0")
_detector: TinyStatisticalDetector | None = None


def get_detector() -> TinyStatisticalDetector:
    global _detector
    if _detector is None:
        manifest_path = ensure_tiny_dataset(PROJECT_ROOT / "examples" / "tiny_dataset")
        frame = pd.read_csv(manifest_path)
        image_paths = [manifest_path.parent / path for path in frame["path"]]
        _detector = TinyStatisticalDetector.fit(image_paths, frame["label"].tolist())
    return _detector


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)) -> dict[str, float | str]:
    suffix = Path(file.filename or "upload.png").suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(await file.read())
        temp_path = Path(handle.name)
    score = float(get_detector().predict_proba([temp_path])[0])
    temp_path.unlink(missing_ok=True)
    return {
        "score": score,
        "label": "fake-like" if score >= 0.5 else "real-like",
        "note": "Toy detector output for API wiring only, not a scientific claim.",
    }


@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)) -> dict[str, str]:
    return {"status": "not_implemented", "note": "Use frame extraction plus image scoring."}


@app.post("/predict/audio")
async def predict_audio(file: UploadFile = File(...)) -> dict[str, str]:
    return {"status": "not_implemented", "note": "Use Wav2Vec2 or WavLM embedding classifier."}
