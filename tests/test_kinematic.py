import numpy as np
import pytest

from motionjudge.features.kinematic import (
    KINEMATIC_FEATURE_NAMES,
    extract_kinematic_features,
)


def test_stationary_identity_motion():
    motion = np.zeros((60, 25, 3), dtype=np.float32)

    features = extract_kinematic_features(motion)

    assert tuple(features.keys()) == KINEMATIC_FEATURE_NAMES
    assert len(features) == 9
    assert all(value == 0.0 for value in features.values())


def test_constant_root_translation():
    motion = np.zeros((60, 25, 3), dtype=np.float32)

    motion[:, 24, 0] = np.arange(60) * 0.1

    features = extract_kinematic_features(motion)

    assert features["root_path_length"] == pytest.approx(5.9)
    assert features["root_net_displacement"] == pytest.approx(5.9)
    assert features["root_step_std"] == pytest.approx(0.0, abs=2e-7)
    assert features["root_step_p95"] == pytest.approx(0.1, abs=5e-7)
    assert features["root_acceleration_proxy_mean"] == pytest.approx(0.0, abs=2e-7)


def test_rotation_change_produces_angular_features():
    motion = np.zeros((60, 25, 3), dtype=np.float32)

    motion[:, 0, 2] = np.linspace(0, 0.59, 60)

    features = extract_kinematic_features(motion)

    assert features["joint_angular_step_mean"] > 0
    assert features["joint_angular_step_max"] > 0
    assert all(np.isfinite(list(features.values())))


def test_invalid_motion_is_rejected():
    motion = np.zeros((59, 25, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        extract_kinematic_features(motion)



