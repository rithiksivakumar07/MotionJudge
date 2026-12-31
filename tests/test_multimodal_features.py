import os

import numpy as np
import pytest

from motionjudge.features.articulation import (
    ARTICULATION_FEATURE_NAMES,
    extract_articulation_features,
)
from motionjudge.features.visual_temporal import (
    VISUAL_FEATURE_NAMES,
    extract_visual_temporal_features,
)
from motionjudge.features.multimodal import (
    MULTIMODAL_FEATURE_NAMES,
    combine_multimodal_features,
    build_multimodal_feature_vector,
    extract_multimodal_features,
)


def test_stationary_articulation_features():
    motion = np.zeros((60, 25, 3), dtype=np.float64)
    features = extract_articulation_features(motion)

    assert tuple(features) == ARTICULATION_FEATURE_NAMES
    assert all(abs(value) < 1e-12 for value in features.values())


def test_moving_articulation_is_detected():
    motion = np.zeros((60, 25, 3), dtype=np.float64)
    motion[:, 0, 2] = np.linspace(0, 1, 60)

    features = extract_articulation_features(motion)

    assert features["articulation_mean_angle"] > 0
    assert features["articulation_moving_joint_ratio"] > 0


def test_visual_extractor_detects_moving_video():
    path = os.path.join(
        os.environ["TEMP"],
        "motionjudge_visual_test.mp4",
    )

    if not os.path.isfile(path):
        pytest.skip("Synthetic visual test video not available.")

    features = extract_visual_temporal_features(path)

    assert tuple(features) == VISUAL_FEATURE_NAMES
    assert len(features) == 11
    assert np.isfinite(list(features.values())).all()
    assert features["global_mean_flow"] > 0


def test_visual_extractor_stationary_video():
    path = os.path.join(
        os.environ["TEMP"],
        "motionjudge_stationary_test.mp4",
    )

    if not os.path.isfile(path):
        pytest.skip("Synthetic stationary video not available.")

    features = extract_visual_temporal_features(path)

    assert abs(features["global_mean_flow"]) < 1e-8
    assert abs(features["moving_pixel_ratio_1px"]) < 1e-8


def test_multimodal_feature_order():
    visual = {
        name: float(index + 1)
        for index, name in enumerate(VISUAL_FEATURE_NAMES)
    }
    articulation = {
        name: float(index + 12)
        for index, name in enumerate(ARTICULATION_FEATURE_NAMES)
    }

    combined = combine_multimodal_features(visual, articulation)
    vector = build_multimodal_feature_vector(combined)

    assert tuple(combined) == MULTIMODAL_FEATURE_NAMES
    assert vector.shape == (18,)
    np.testing.assert_array_equal(vector, np.arange(1, 19))


def test_multimodal_rejects_non_finite_values():
    visual = {
        name: 1.0
        for name in VISUAL_FEATURE_NAMES
    }
    articulation = {
        name: 1.0
        for name in ARTICULATION_FEATURE_NAMES
    }

    visual[VISUAL_FEATURE_NAMES[0]] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        combine_multimodal_features(visual, articulation)


def test_multimodal_rejects_missing_features():
    visual = {
        name: 1.0
        for name in VISUAL_FEATURE_NAMES[:-1]
    }
    articulation = {
        name: 1.0
        for name in ARTICULATION_FEATURE_NAMES
    }

    with pytest.raises(ValueError, match="missing or unexpected"):
        combine_multimodal_features(visual, articulation)
