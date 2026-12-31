"""Kinematic feature extraction for MotionJudge."""

import numpy as np
from scipy.spatial.transform import Rotation

from motionjudge.preprocessing.motion_validator import (
    validate_motion_sequence,
)


KINEMATIC_FEATURE_NAMES = (
    "root_path_length",
    "root_net_displacement",
    "root_step_std",
    "root_step_p95",
    "joint_angular_step_mean",
    "joint_angular_step_std",
    "joint_angular_step_p95",
    "joint_angular_step_max",
    "root_acceleration_proxy_mean",
)


def extract_kinematic_features(motion: np.ndarray) -> dict[str, float]:
    """
    Extract the nine historical MotionJudge kinematic features.

    Input:
        SMPL motion array with shape (60, 25, 3).

    Interpretation:
        First 24 entries: axis-angle joint rotations.
        Final entry: global root translation.

    Angular features are per-frame angular displacements,
    not angular velocities.
    """
    validate_motion_sequence(motion)

    motion = motion.astype(np.float64, copy=False)

    # Global root translation: (60, 3)
    root = motion[:, 24, :]

    root_vectors = np.diff(root, axis=0)
    root_steps = np.linalg.norm(root_vectors, axis=1)

    root_path_length = np.sum(root_steps)
    root_net_displacement = np.linalg.norm(root[-1] - root[0])
    root_step_std = np.std(root_steps)
    root_step_p95 = np.percentile(root_steps, 95)

    root_acceleration_vectors = np.diff(root_vectors, axis=0)
    root_acceleration_proxy = np.linalg.norm(
        root_acceleration_vectors,
        axis=1,
    )
    root_acceleration_proxy_mean = np.mean(root_acceleration_proxy)

    # Convert 24 joint axis-angle rotations to rotation matrices.
    # Shape: (60, 24, 3, 3)
    axis_angles = motion[:, :24, :].reshape(-1, 3)
    rotation_matrices = Rotation.from_rotvec(
        axis_angles
    ).as_matrix().reshape(60, 24, 3, 3)

    # Relative rotations: R_t.T @ R_(t+1)
    relative_rotations = np.matmul(
        np.swapaxes(rotation_matrices[:-1], -1, -2),
        rotation_matrices[1:],
    )

    relative_rotvecs = Rotation.from_matrix(
        relative_rotations.reshape(-1, 3, 3)
    ).as_rotvec()

    angular_steps = np.linalg.norm(
        relative_rotvecs, axis=1
    )

    joint_angular_step_mean = np.mean(angular_steps)
    joint_angular_step_std = np.std(angular_steps)
    joint_angular_step_p95 = np.percentile(angular_steps, 95)
    joint_angular_step_max = np.max(angular_steps)

    features = {
        "root_path_length": root_path_length,
        "root_net_displacement": root_net_displacement,
        "root_step_std": root_step_std,
        "root_step_p95": root_step_p95,
        "joint_angular_step_mean": joint_angular_step_mean,
        "joint_angular_step_std": joint_angular_step_std,
        "joint_angular_step_p95": joint_angular_step_p95,
        "joint_angular_step_max": joint_angular_step_max,
        "root_acceleration_proxy_mean": root_acceleration_proxy_mean,
    }

    return {name: float(features[name]) for name in KINEMATIC_FEATURE_NAMES}
