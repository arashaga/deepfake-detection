from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def notebook(cells: list[dict[str, object]]) -> dict[str, object]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


SETUP = """from pathlib import Path
import sys

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))
PROJECT_ROOT
"""


NOTEBOOKS = {
    "00_quickstart_colab.ipynb": notebook(
        [
            markdown(
                """# 00 Quickstart

Run the repo path on the generated tiny dataset. The tiny detector is a smoke-test model, not a real forensic detector.
"""
            ),
            code(SETUP),
            code(
                """import pandas as pd
from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset

manifest_path = ensure_tiny_dataset(PROJECT_ROOT / 'examples' / 'tiny_dataset')
frame = pd.read_csv(manifest_path)
frame.head()
"""
            ),
            code(
                """from deepfake_detection_lab.models.image_baselines.tiny_statistical import TinyStatisticalDetector
from deepfake_detection_lab.evaluation.metrics import binary_classification_report, confusion_matrix_frame

train = frame[frame.split == 'train'].copy()
test = frame[frame.split == 'test'].copy()
train_paths = [manifest_path.parent / path for path in train.path]
test_paths = [manifest_path.parent / path for path in test.path]
detector = TinyStatisticalDetector.fit(train_paths, train.label.tolist())
scores = detector.predict_proba(test_paths)
labels = [1 if label == 'fake' else 0 for label in test.label]
binary_classification_report(labels, scores).to_dict()
"""
            ),
            code("""confusion_matrix_frame(labels, scores)
"""),
        ]
    ),
    "01_dataset_audit.ipynb": notebook(
        [
            markdown(
                """# 01 Dataset Audit

Audit manifests before training any model.
"""
            ),
            code(SETUP),
            code(
                """from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset
from deepfake_detection_lab.data.dataset_registry import default_registry, audit_manifest

ensure_tiny_dataset(PROJECT_ROOT / 'examples' / 'tiny_dataset')
registry = default_registry(PROJECT_ROOT)
registry.names()
"""
            ),
            code(
                """record = registry.get('tiny_demo')
audit = audit_manifest(record)
audit
"""
            ),
            code("""audit.groupby(['split', 'label']).size().rename('count').reset_index()
"""),
        ]
    ),
    "02_train_image_baseline.ipynb": notebook(
        [
            markdown(
                """# 02 Train Image Baseline

Use the synthetic tiny dataset for an immediate smoke test, then switch to a balanced Hugging Face image subset for a more realistic toy run.
"""
            ),
            code(SETUP),
            code(
                """import pandas as pd
from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset
from deepfake_detection_lab.models.image_baselines.tiny_statistical import TinyStatisticalDetector
from deepfake_detection_lab.evaluation.metrics import binary_classification_report

manifest_path = ensure_tiny_dataset(PROJECT_ROOT / 'examples' / 'tiny_dataset')
frame = pd.read_csv(manifest_path)
train = frame[frame.split == 'train']
test = frame[frame.split == 'test']
detector = TinyStatisticalDetector.fit([manifest_path.parent / p for p in train.path], train.label.tolist())
scores = detector.predict_proba([manifest_path.parent / p for p in test.path])
labels = [1 if label == 'fake' else 0 for label in test.label]
binary_classification_report(labels, scores).to_dict()
"""
            ),
            markdown(
                """## Hugging Face Image Subset

For this toy project, use 600 images total: 300 real and 300 fake. That is large enough to make the train/validation/test split meaningful, but still much smaller than the 24 GB upstream ZIP.
"""
            ),
            code(
                """from deepfake_detection_lab.data.hf_deepfake_vs_real import prepare_deepfake_vs_real_60k_subset

hf_manifest_path = prepare_deepfake_vs_real_60k_subset(
    PROJECT_ROOT / 'data' / 'external' / 'deepfake_vs_real_60k_sample',
    images_per_label=300,
    seed=42,
)
hf_frame = pd.read_csv(hf_manifest_path)
hf_frame.groupby(['split', 'label']).size().unstack(fill_value=0)
"""
            ),
            code(
                """hf_train = hf_frame[hf_frame.split == 'train'].copy()
hf_test = hf_frame[hf_frame.split == 'test'].copy()

hf_detector = TinyStatisticalDetector.fit(
    [hf_manifest_path.parent / path for path in hf_train.path],
    hf_train.label.tolist(),
)
hf_scores = hf_detector.predict_proba([hf_manifest_path.parent / path for path in hf_test.path])
hf_labels = [1 if label == 'fake' else 0 for label in hf_test.label]
binary_classification_report(hf_labels, hf_scores).to_dict()
"""
            ),
            markdown(
                """## GPU Baseline Swap

On Colab or a GPU workstation, use this Hugging Face manifest as the starting point for fine-tuning EfficientNet or ConvNeXt. Keep a held-out dataset for cross-dataset evaluation.
"""
            ),
            code(
                """# Example scoring wrapper after you have fine-tuned and loaded a checkpoint.
# from deepfake_detection_lab.models.image_baselines.timm_detector import TimmBinaryClassifier
# detector = TimmBinaryClassifier('convnext_tiny', pretrained=True)
# scores = detector.predict_proba([hf_manifest_path.parent / path for path in hf_test.path], batch_size=16)
"""
            ),
        ]
    ),
    "03_cross_dataset_failure.ipynb": notebook(
        [
            markdown(
                """# 03 Cross-Dataset Failure

Use robustness transforms as a tiny stand-in for dataset shift, then replace the target with a real second dataset.
"""
            ),
            code(SETUP),
            code(
                """import pandas as pd
from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset
from deepfake_detection_lab.models.image_baselines.tiny_statistical import TinyStatisticalDetector
from deepfake_detection_lab.evaluation.robustness_eval import run_image_robustness_eval

manifest_path = ensure_tiny_dataset(PROJECT_ROOT / 'examples' / 'tiny_dataset')
frame = pd.read_csv(manifest_path)
train = frame[frame.split == 'train']
test = frame[frame.split == 'test']
detector = TinyStatisticalDetector.fit([manifest_path.parent / p for p in train.path], train.label.tolist())
test_paths = [manifest_path.parent / p for p in test.path]
labels = [1 if label == 'fake' else 0 for label in test.label]
run_image_robustness_eval(detector, test_paths, labels)
"""
            ),
        ]
    ),
    "04_audio_video_fusion.ipynb": notebook(
        [
            markdown(
                """# 04 Audio-Video Fusion

Start with frame aggregation and late fusion. Swap in Wav2Vec2, WavLM, CLIP, or DINOv2 embeddings on a real multimodal dataset.
"""
            ),
            code(SETUP),
            code(
                """import numpy as np
import pandas as pd
from deepfake_detection_lab.models.video.frame_aggregation import aggregate_by_video
from deepfake_detection_lab.models.multimodal.late_fusion import weighted_average_fusion, LogisticStackingFusion

frame_scores = pd.DataFrame({
    'video_id': ['a', 'a', 'a', 'b', 'b', 'b', 'c', 'c', 'c'],
    'score': [0.10, 0.20, 0.15, 0.72, 0.80, 0.65, 0.55, 0.60, 0.58],
})
video_scores = aggregate_by_video(frame_scores, method='logit_mean')
video_scores
"""
            ),
            code(
                """visual = video_scores.score.to_numpy()
audio = np.array([0.15, 0.62, 0.70])
labels = ['real', 'fake', 'fake']
weighted_average_fusion({'audio': audio, 'video': visual}, weights={'audio': 0.4, 'video': 0.6})
"""
            ),
            code(
                """fusion = LogisticStackingFusion().fit({'audio': audio, 'video': visual}, labels)
fusion.predict_proba({'audio': audio, 'video': visual})
"""
            ),
        ]
    ),
    "05_explainability_calibration.ipynb": notebook(
        [
            markdown(
                """# 05 Explainability And Calibration

Generate an occlusion heatmap and reliability numbers for the tiny demo path.
"""
            ),
            code(SETUP),
            code(
                """import pandas as pd
from deepfake_detection_lab.data.tiny_dataset import ensure_tiny_dataset
from deepfake_detection_lab.models.image_baselines.tiny_statistical import TinyStatisticalDetector
from deepfake_detection_lab.evaluation.calibration import calibration_report
from deepfake_detection_lab.evaluation.explainability import occlusion_sensitivity, overlay_heatmap

manifest_path = ensure_tiny_dataset(PROJECT_ROOT / 'examples' / 'tiny_dataset')
frame = pd.read_csv(manifest_path)
train = frame[frame.split == 'train']
test = frame[frame.split == 'test']
detector = TinyStatisticalDetector.fit([manifest_path.parent / p for p in train.path], train.label.tolist())
test_paths = [manifest_path.parent / p for p in test.path]
scores = detector.predict_proba(test_paths)
labels = [1 if label == 'fake' else 0 for label in test.label]
report = calibration_report(labels, scores)
report.ece, report.brier
"""
            ),
            code(
                """image_path = test_paths[0]
heatmap = occlusion_sensitivity(image_path, detector.predict_proba, patch_size=32, stride=32)
output_path = PROJECT_ROOT / 'outputs' / 'tiny_occlusion_heatmap.png'
overlay_heatmap(image_path, heatmap, output_path)
output_path
"""
            ),
        ]
    ),
}


def main() -> None:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    for file_name, payload in NOTEBOOKS.items():
        path = NOTEBOOK_DIR / file_name
        path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
