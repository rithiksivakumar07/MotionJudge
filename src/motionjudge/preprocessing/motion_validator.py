"""Validation utilities for MotionJudge motion sequences."""

import numpy as np

from motionjudge.config.settings import (
    MOTION_SEQUENCE_LENGTH,
    NUM_SMPL_JOINTS,
)


EXPECTED_MOTION_SHAPE = (
    MOTION_SEQUENCE_LENGTH,
    NUM_SMPL_JOINTS,
    3,
)


class MotionValidationError(ValueError):
    """Raised when a motion sequence violates the data contract."""


def validate_motion_sequence(motion: np.ndarray) -> np.ndarray:
    """
    Validate one MotionPercept SMPL motion sequence.

    Expected shape: (60, 25, 3).
    The input is not modified.
    """
    if not isinstance(motion, np.ndarray):
        raise MotionValidationError(
            "Motion sequence must be a NumPy array."
        )

    if motion.shape != EXPECTED_MOTION_SHAPE:
        raise MotionValidationError(
            f"Expected shape {EXPECTED_MOTION_SHAPE}, "
            f"received {motion.shape}."
        )

    if not np.issubdtype(motion.dtype, np.number):
        raise MotionValidationError(
            "Motion sequence must contain numeric values."
        )

    if not np.isfinite(motion).all():
        raise MotionValidationError(
            "Motion sequence contains NaN or infinite values."
        )

    return motion
