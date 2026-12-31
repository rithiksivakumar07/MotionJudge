"""Validation utilities for pairwise motion preferences."""

import numpy as np

from motionjudge.preprocessing.motion_validator import (
    validate_motion_sequence,
)


def validate_preference_pair(
    motion_a: np.ndarray,
    motion_b: np.ndarray,
    label: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Validate a pair of motions and its preference label.

    Label 1: motion A is preferred.
    Label 0: motion B is preferred.
    """
    validated_a = validate_motion_sequence(motion_a)
    validated_b = validate_motion_sequence(motion_b)

    if isinstance(label, (bool, np.bool_)):
        raise ValueError("Boolean values are not valid preference labels.")

    if not isinstance(label, (int, np.integer)):
        raise ValueError("Preference label must be integer 0 or 1.")

    if label not in (0, 1):
        raise ValueError("Preference label must be 0 or 1.")

    return validated_a, validated_b, int(label)
