"""Multimodal feature integration for MotionJudge."""

from pathlib import Path

import numpy as np

from motionjudge.features.articulation import (
    ARTICULATION_FEATURE_NAMES,
    extract_articulation_features,
)
from motionjudge.features.visual_temporal import (
    VISUAL_FEATURE_NAMES,
    extract_visual_temporal_features,
)


MULTIMODAL_FEATURE_NAMES = (
    VISUAL_FEATURE_NAMES + ARTICULATION_FEATURE_NAMES
)


def combine_multimodal_features(
    visual_features: dict[str, float],
    articulation_features: dict[str, float],
) -> dict[str, float]:
    """Combine visual and articulation features in fusion-model order."""

    expected_visual = set(VISUAL_FEATURE_NAMES)
    expected_articulation = set(ARTICULATION_FEATURE_NAMES)

    if set(visual_features) != expected_visual:
        raise ValueError(
            "Visual features have missing or unexpected names."
        )

    if set(articulation_features) != expected_articulation:
        raise ValueError(
            "Articulation features have missing or unexpected names."
        )

    combined = {}

    for name in VISUAL_FEATURE_NAMES:
        combined[name] = float(visual_features[name])

    for name in ARTICULATION_FEATURE_NAMES:
        combined[name] = float(articulation_features[name])

    values = np.asarray(
        list(combined.values()),
        dtype=np.float64,
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Multimodal features contain non-finite values."
        )

    return combined


def extract_multimodal_features(
    video_path: str | Path,
    motion: np.ndarray,
) -> dict[str, float]:
    """
    Extract and combine visual-temporal and articulation features.

    The video and motion sequence must represent the same motion.
    """

    visual_features = extract_visual_temporal_features(video_path)
    articulation_features = extract_articulation_features(motion)

    return combine_multimodal_features(
        visual_features,
        articulation_features,
    )


def build_multimodal_feature_vector(
    features: dict[str, float],
) -> np.ndarray:
    """Convert combined features into the exact 18-feature model order."""

    if set(features) != set(MULTIMODAL_FEATURE_NAMES):
        raise ValueError(
            "Multimodal features have missing or unexpected names."
        )

    vector = np.asarray(
        [features[name] for name in MULTIMODAL_FEATURE_NAMES],
        dtype=np.float64,
    )

    if not np.isfinite(vector).all():
        raise ValueError(
            "Multimodal feature vector contains non-finite values."
        )

    return vector
