import numpy as np
import pytest

from motionjudge.features.kinematic import KINEMATIC_FEATURE_NAMES
from motionjudge.features.pairwise import build_pairwise_features


def make_features(offset=0.0):
    return {
        name: float(i + offset)
        for i, name in enumerate(KINEMATIC_FEATURE_NAMES)
    }


def test_pairwise_difference():
    a = make_features(2.0)
    b = make_features(0.0)

    result = build_pairwise_features(a, b)

    assert result.shape == (9,)
    assert np.allclose(result, 2.0)


def test_pair_reversal_symmetry():
    a = make_features(3.0)
    b = make_features(1.0)

    forward = build_pairwise_features(a, b)
    reverse = build_pairwise_features(b, a)

    assert np.allclose(forward, -reverse)


def test_identical_features_produce_zero():
    a = make_features(5.0)

    result = build_pairwise_features(a, a)

    assert np.allclose(result, 0.0)


def test_missing_feature_is_rejected():
    a = make_features()
    b = make_features()
    b.pop(KINEMATIC_FEATURE_NAMES[0])

    with pytest.raises(ValueError):
        build_pairwise_features(a, b)


def test_non_finite_feature_is_rejected():
    a = make_features()
    b = make_features()
    a[KINEMATIC_FEATURE_NAMES[0]] = np.nan

    with pytest.raises(ValueError):
        build_pairwise_features(a, b)

def test_missing_feature_in_motion_a_is_rejected():
    a = make_features()
    b = make_features()
    a.pop(KINEMATIC_FEATURE_NAMES[0])

    with pytest.raises(
        ValueError,
        match="Motion A has missing or unexpected features",
    ):
        build_pairwise_features(a, b)


def test_non_finite_feature_in_motion_b_is_rejected():
    a = make_features()
    b = make_features()
    b[KINEMATIC_FEATURE_NAMES[0]] = np.inf

    with pytest.raises(
        ValueError,
        match="Motion B features contain non-finite values",
    ):
        build_pairwise_features(a, b)