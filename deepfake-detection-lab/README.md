# Deepfake Detection Lab

Deepfake Detection Lab is a notebook-first sample repository for learning how modern deepfake detection benchmarks are built. It emphasizes data auditing, baseline comparison, cross-dataset failure, robustness, calibration, explainability, and simple multimodal fusion.

The repository is designed for a blog or class setting. It includes a tiny toy dataset so the code path can run immediately, plus registry templates for real datasets that students must obtain according to each dataset's terms.

## What This Repo Teaches

- How to structure image, video, audio, and multimodal deepfake detection experiments.
- Why single-dataset accuracy can be misleading.
- How image baselines compare with foundation-model embedding baselines.
- How frame-level video scores can be aggregated into clip-level predictions.
- How audio and visual predictions can be fused.
- How robustness tests, confidence calibration, and heatmaps reveal failure modes.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest
```

For Colab, open `notebooks/00_quickstart_colab.ipynb` and run the install cell first.

## Repository Map

```text
deepfake_detection_lab/
  data/                 Dataset manifests, media extraction, transforms
  models/               Image, foundation, video, audio, and fusion baselines
  evaluation/           Metrics, cross-dataset evaluation, robustness, calibration, explainability
app/                    Gradio and FastAPI demos
configs/                YAML experiment configs
docs/                   Dataset notes, model cards, blog outline, paper notes
examples/tiny_dataset/  Small generated fixture dataset for smoke tests
notebooks/              Student learning path
tests/                  Fast unit and smoke tests
```

## Big Picture By Module

This repo is organized like a small benchmark lab. The notebooks are the teaching interface, while the Python modules hold reusable code that students can inspect, test, and extend.

### `deepfake_detection_lab/data`

The data module answers the question: "What media do we have, where is it, and how do we prepare it consistently?"

- `dataset_registry.py` defines dataset records and manifest auditing. A manifest is a CSV that points to media files and labels such as `real` or `fake`.
- `tiny_dataset.py` generates a tiny synthetic dataset so the repo can run without downloading real deepfake data. Its `real` and `fake` labels are toy labels only: both image types are generated locally.
- `frame_extraction.py` samples frames from videos so video detectors can reuse image models.
- `face_crop.py` provides a simple OpenCV face-crop path with explicit fallback behavior.
- `audio_extraction.py` extracts mono 16 kHz audio for audio models such as Wav2Vec2 and WavLM.
- `transforms.py` contains resize, compression, blur, noise, and re-encoding-style transforms used for robustness tests.

### `deepfake_detection_lab/models/image_baselines`

The image baseline module answers: "Can a model classify an image or cropped face as real-like or fake-like?"

- `tiny_statistical.py` is a small teaching model. It converts each image into simple color and texture statistics, then trains logistic regression. It is useful for learning the pipeline, not for real forensic claims.
- `timm_detector.py` wraps modern image backbones from `timm`, such as EfficientNet and ConvNeXt, behind a common `predict_proba` API.
- `efficientnet.py`, `convnext.py`, and `xception.py` are thin convenience entry points for common image baselines.

### `deepfake_detection_lab/models/foundation_models`

The foundation-model module answers: "Can pretrained visual embeddings help when we have limited labeled data?"

- `clip_detector.py` uses CLIP image embeddings plus a small classifier head.
- `dinov2_detector.py` uses DINOv2 visual embeddings plus a small classifier head.
- `embedding_classifier.py` contains the reusable logistic-regression head used on top of frozen embeddings.

These models are useful for comparison because they separate representation learning from the final binary classifier.

### `deepfake_detection_lab/models/video`

The video module answers: "How do we turn frame-level evidence into a video-level decision?"

- `frame_aggregation.py` combines per-frame scores using mean, median, max, percentile, or logit-mean aggregation.
- `timesformer_detector.py` and `swin_video_detector.py` are extension points for heavier video transformer experiments.

For students, frame aggregation is the simplest first video baseline because it reuses the image pipeline.

### `deepfake_detection_lab/models/audio`

The audio module answers: "Can the audio track provide evidence that the media was manipulated?"

- `audio_embedding_classifier.py` extracts frozen audio embeddings and trains a small classifier.
- `wav2vec2_detector.py` configures the audio baseline around Wav2Vec2.
- `wavlm_detector.py` configures the audio baseline around WavLM.

Audio is especially important for multimodal deepfakes, but labels can be tricky because some videos are visually manipulated while the audio remains untouched.

### `deepfake_detection_lab/models/multimodal`

The multimodal module answers: "How do we combine visual and audio evidence?"

- `late_fusion.py` combines already-computed modality scores with weighted averaging or logistic stacking.
- `cross_attention_fusion.py` is an educational PyTorch block for learning how audio and video embeddings can attend to each other.

Late fusion is the recommended first baseline because it is simple, inspectable, and easier to debug.

### `deepfake_detection_lab/evaluation`

The evaluation module answers: "How do we know whether a detector is actually reliable?"

- `metrics.py` computes accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision, EER, confusion matrices, and bootstrap intervals.
- `cross_dataset_eval.py` supports train-on-one-dataset and test-on-another workflows, which are central to deepfake benchmark realism.
- `robustness_eval.py` measures how scores change under compression, blur, resizing, and noise.
- `calibration.py` measures whether model confidence matches observed correctness using ECE, Brier score, reliability bins, and temperature scaling.
- `explainability.py` contains occlusion heatmaps and a minimal Grad-CAM helper for image models.

This module is what makes the repo benchmark-oriented rather than just a training script.

### `notebooks`

The notebooks are the student learning path. They show the workflow in order:

1. Generate the tiny dataset and run a complete smoke test.
2. Audit a dataset manifest.
3. Train an image baseline.
4. Study cross-dataset failure and robustness.
5. Try audio-video fusion.
6. Inspect explanations and calibration.

The notebooks are intentionally small at first so students can understand the pipeline before moving to large datasets.

### `app`

The app module answers: "How might a trained detector be exposed to users?"

- `gradio_demo.py` provides a simple upload-and-score UI.
- `fastapi_service.py` provides API endpoints for service-style inference.

Both app examples use the tiny detector by default so they can run quickly. A real deployment would replace that toy detector with a validated model and stronger uncertainty messaging.

### `configs`

The config files keep experiment settings outside the code. They define choices such as dataset manifest paths, model names, image sizes, batch sizes, learning rates, and evaluation thresholds.

### `examples/tiny_dataset`

This folder holds the generated toy fixture data. It exists only to make tests and notebooks runnable without external datasets. It is not a scientific benchmark and should not be described as real human media.

### `docs`

The docs folder supports the blog/classroom story:

- `datasets.md` explains manifest expectations and real dataset considerations.
- `model_cards.md` summarizes baseline limitations.
- `paper_notes.md` connects the repo design to DeepfakeBench, DeepfakeBench-MM, DFBench, and MARE.
- `blog_outline.md` gives a narrative path for turning the repo into an article.

### `tests`

The tests protect the teaching path. They check that the tiny dataset can be generated, the tiny detector can score images, metrics behave correctly, transforms and aggregation work, and notebooks are valid JSON.

### `scripts`

The scripts folder contains runnable helpers:

- `run_tiny_demo.py` runs the tiny end-to-end path from the command line.
- `generate_notebooks.py` regenerates the notebook files from structured Python definitions.

## How The Pieces Fit Together

The intended flow is:

```text
dataset manifest
-> media preparation: frames, crops, audio, transforms
-> model scoring: image, foundation, video, audio, or fusion
-> evaluation: metrics, robustness, calibration, explainability
-> notebook or app presentation
```

The tiny dataset uses this same flow, but with generated toy images. Real research use should replace it with official datasets loaded through manifests.

## Safety And Ethics

This project is for detection research education only. It does not include deepfake generation code, identity attribution, or claims that a score is proof that a person is real or fake. Detection systems can fail under domain shift, compression, adversarial editing, makeup, lighting, accessibility devices, and many ordinary capture conditions. Always report uncertainty and never use this sample project as an authoritative classifier.

Real datasets may contain sensitive human media. Students should follow dataset licenses, consent requirements, institutional policies, and local law. The tiny dataset in this repo is synthetic toy data and must not be used to claim scientific performance.

## First-Version Baselines

- Image baseline: EfficientNet or ConvNeXt from `timm` on cropped or full-frame faces.
- Foundation baseline: CLIP or DINOv2 embeddings plus a small classifier head.
- Video baseline: sample frames, score each frame, aggregate scores over time.
- Audio baseline: Wav2Vec2 or WavLM embeddings plus a classifier head.
- Multimodal baseline: late fusion and an educational cross-attention fusion module.

## License

License is intentionally not finalized yet. Choose a code license before publishing the repository.
