from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def aggregate_frame_scores(scores: list[float] | np.ndarray, method: str = "mean") -> float:
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot aggregate an empty score list")
    if method == "mean":
        return float(values.mean())
    if method == "median":
        return float(np.median(values))
    if method == "max":
        return float(values.max())
    if method == "percentile90":
        return float(np.percentile(values, 90))
    if method == "logit_mean":
        clipped = np.clip(values, 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped))
        mean_logit = logits.mean()
        return float(1 / (1 + math.exp(-mean_logit)))
    raise ValueError(f"Unknown aggregation method: {method}")


@dataclass(frozen=True)
class FrameAggregationResult:
    video_id: str
    score: float
    num_frames: int
    method: str


def aggregate_by_video(rows, video_column: str = "video_id", score_column: str = "score", method: str = "mean"):
    import pandas as pd

    results: list[dict[str, object]] = []
    for video_id, group in rows.groupby(video_column):
        scores = group[score_column].to_numpy(dtype=float)
        results.append(
            {
                "video_id": video_id,
                "score": aggregate_frame_scores(scores, method=method),
                "num_frames": int(len(group)),
                "method": method,
            }
        )
    return pd.DataFrame(results)
