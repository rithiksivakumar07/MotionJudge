import numpy as np
import pytest

from motionjudge.preprocessing.motion_validator import (
    MotionValidationError,
    validate_motion_sequence,
)
from motionjudge.preprocessing.pair_validator import (
    validate_preference_pair,
)


def valid_motion():
    return np.zeros((60, 25, 3), dtype=np.float32)


def test_valid_motion():
    motion = valid_motion()
    assert validate_motion_sequence(motion) is motion


@pytest.mark.parametrize(
    "shape",
    [(59, 25, 3), (60, 24, 3), (60, 25, 2)],
)
def test_invalid_motion_shape(shape):
    with pytest.raises(MotionValidationError):
        validate_motion_sequence(np.zeros(shape))


def test_motion_with_nan():
    motion = valid_motion()
    motion[0, 0, 0] = np.nan

    with pytest.raises(MotionValidationError):
        validate_motion_sequence(motion)


def test_valid_preference_labels():
    a = valid_motion()
    b = np.ones((60, 25, 3), dtype=np.float32)

    assert validate_preference_pair(a, b, 1)[2] == 1
    assert validate_preference_pair(a, b, 0)[2] == 0


@pytest.mark.parametrize("label", [-1, 2, 0.5, True, None])
def test_invalid_preference_labels(label):
    with pytest.raises(ValueError):
        validate_preference_pair(
            valid_motion(),
            valid_motion(),
            label,
        )

def test_non_numpy_input_is_rejected():
    motion = [[0.0] * 3] * 60

    with pytest.raises(
        MotionValidationError,
        match="must be a NumPy array",
    ):
        validate_motion_sequence(motion)


def test_non_numeric_motion_is_rejected():
    motion = np.full((60, 25, 3), "invalid", dtype=str)

    with pytest.raises(
        MotionValidationError,
        match="must contain numeric values",
    ):
        validate_motion_sequence(motion)