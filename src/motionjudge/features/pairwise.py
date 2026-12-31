"""Pairwise feature construction for MotionJudge."""

import numpy as np

from motionjudge.features.kinematic import KINEMATIC_FEATURE_NAMES


def build_pairwise_features(
    features_a: dict[str, float],
    features_b: dict[str, float],
) -> np.ndarray:
    """
    Construct a pairwise difference vector: features_A - features_B.

    The output follows the historical nine-feature ordering.
    """
    expected = set(KINEMATIC_FEATURE_NAMES)

    if set(features_a) != expected:
        raise ValueError("Motion A has missing or unexpected features.")

    if set(features_b) != expected:
        raise ValueError("Motion B has missing or unexpected features.")

    values_a = np.array(
        [features_a[name] for name in KINEMATIC_FEATURE_NAMES],
        dtype=np.float64,
    )
    values_b = np.array(
        [features_b[name] for name in KINEMATIC_FEATURE_NAMES],
        dtype=np.float64,
    )

    if not np.isfinite(values_a).all():
        raise ValueError("Motion A features contain non-finite values.")

    if not np.isfinite(values_b).all():
        raise ValueError("Motion B features contain non-finite values.")

    return values_a - values_b
