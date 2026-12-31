"""Articulation feature extraction for MotionJudge."""

import numpy as np
from scipy.spatial.transform import Rotation

from motionjudge.preprocessing.motion_validator import (
    validate_motion_sequence,
)


ARTICULATION_FEATURE_NAMES = (
    "articulation_mean_angle",
    "articulation_median_angle",
    "articulation_p95_angle",
    "articulation_max_angle",
    "articulation_angle_std",
    "articulation_moving_joint_ratio",
    "articulation_temporal_variation",
)


def extract_articulation_features(
    motion: np.ndarray,
) -> dict[str, float]:
    """
    Extract seven articulation features from an SMPL motion sequence.

    Input:
        Motion array with shape (60, 25, 3).

    The first 24 entries contain axis-angle joint rotations.
    Angular displacements are calculated using R_t.T @ R_(t+1).

    These are per-frame angular displacements, not angular velocities.
    """

    validate_motion_sequence(motion)
    motion = motion.astype(np.float64, copy=False)

    axis_angles = motion[:, :24, :].reshape(-1, 3)

    rotation_matrices = Rotation.from_rotvec(
        axis_angles
    ).as_matrix().reshape(60, 24, 3, 3)

    relative_rotations = np.matmul(
        np.swapaxes(rotation_matrices[:-1], -1, -2),
        rotation_matrices[1:],
    )

    relative_rotvecs = Rotation.from_matrix(
        relative_rotations.reshape(-1, 3, 3)
    ).as_rotvec()

    angular_displacements = np.linalg.norm(
        relative_rotvecs, axis=1
    ).reshape(59, 24)

    per_transition_mean = np.mean(
        angular_displacements, axis=1
    )

    features = {
        "articulation_mean_angle": np.mean(
            angular_displacements
        ),
        "articulation_median_angle": np.median(
            angular_displacements
        ),
        "articulation_p95_angle": np.percentile(
            angular_displacements, 95
        ),
        "articulation_max_angle": np.max(
            angular_displacements
        ),
        "articulation_angle_std": np.std(
            angular_displacements
        ),
        "articulation_moving_joint_ratio": np.mean(
            angular_displacements > 0.01
        ),
        "articulation_temporal_variation": np.std(
            per_transition_mean
        ),
    }

    return {
        name: float(features[name])
        for name in ARTICULATION_FEATURE_NAMES
    }
