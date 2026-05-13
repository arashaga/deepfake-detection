from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import gradio as gr
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset
from deepfake_detection_lab.evaluation.explainability import occlusion_sensitivity, overlay_heatmap
from deepfake_detection_lab.models.image_baselines.tiny_statistical import TinyStatisticalDetector


def _load_demo_detector() -> TinyStatisticalDetector:
    manifest_path = ensure_tiny_dataset(PROJECT_ROOT / "examples" / "tiny_dataset")
    frame = pd.read_csv(manifest_path)
    image_paths = [manifest_path.parent / path for path in frame["path"]]
    return TinyStatisticalDetector.fit(image_paths, frame["label"].tolist())


DETECTOR = _load_demo_detector()


def score_image(image_path: str):
    if image_path is None:
        return "Upload an image.", None
    score = float(DETECTOR.predict_proba([image_path])[0])
    with tempfile.TemporaryDirectory() as temp_dir:
        heatmap = occlusion_sensitivity(image_path, DETECTOR.predict_proba, patch_size=32, stride=24)
        output_path = Path(temp_dir) / "heatmap.png"
        overlay_heatmap(image_path, heatmap, output_path)
        copied = Path(tempfile.gettempdir()) / "deepfake_lab_heatmap.png"
        copied.write_bytes(output_path.read_bytes())
    label = "fake-like" if score >= 0.5 else "real-like"
    text = f"Toy detector score: {score:.3f} ({label}). This is not a scientific claim."
    return text, str(copied)


demo = gr.Interface(
    fn=score_image,
    inputs=gr.Image(type="filepath", label="Image"),
    outputs=[gr.Textbox(label="Score"), gr.Image(label="Occlusion heatmap")],
    title="Deepfake Detection Lab",
    description="Toy image detector for smoke testing the repo path. Use real datasets for benchmark claims.",
)


if __name__ == "__main__":
    demo.launch()
