import numpy as np
from PIL import Image

from deepfake_detection_lab.data.frame_extraction import sample_frame_indices
from deepfake_detection_lab.data.transforms import default_robustness_suite
from deepfake_detection_lab.models.multimodal.late_fusion import weighted_average_fusion
from deepfake_detection_lab.models.video.frame_aggregation import aggregate_frame_scores


def test_sample_frame_indices_are_deterministic() -> None:
    assert sample_frame_indices(frame_count=10, num_frames=4) == [0, 3, 6, 9]


def test_robustness_transforms_return_images() -> None:
    image = Image.new("RGB", (32, 32), color=(120, 80, 200))
    for transform in default_robustness_suite()[:3]:
        transformed = transform.apply(image)
        assert transformed.size == image.size


def test_aggregation_and_weighted_fusion() -> None:
    assert 0 <= aggregate_frame_scores([0.2, 0.8], method="logit_mean") <= 1
    fused = weighted_average_fusion(
        {"audio": np.array([0.2, 0.9]), "video": np.array([0.4, 0.7])},
        weights={"audio": 0.25, "video": 0.75},
    )
    assert fused.shape == (2,)
    assert np.all((fused >= 0) & (fused <= 1))
