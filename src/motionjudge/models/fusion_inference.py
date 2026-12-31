"""Portable NumPy inference for the MotionJudge fusion reconstruction."""

import json
from pathlib import Path

import numpy as np


FUSION_FEATURE_NAMES = (
    "diff_global_mean_flow",
    "diff_mean_dynamic_flow",
    "diff_median_dynamic_flow",
    "diff_dynamic_flow_std",
    "diff_dynamic_flow_p95",
    "diff_dynamic_flow_max",
    "diff_moving_pixel_ratio_1px",
    "diff_dynamic_region_fraction",
    "diff_temporal_flow_variation",
    "diff_flow_field_change_mean",
    "diff_background_flow_mean",
    "diff_articulation_mean_angle",
    "diff_articulation_median_angle",
    "diff_articulation_p95_angle",
    "diff_articulation_max_angle",
    "diff_articulation_angle_std",
    "diff_articulation_moving_joint_ratio",
    "diff_articulation_temporal_variation",
)


class FusionPreferenceInference:
    """Run predictions using the exported fusion reconstruction parameters."""

    def __init__(self, artifact_path: str | Path):
        artifact_path = Path(artifact_path)

        with artifact_path.open("r", encoding="utf-8") as file:
            artifact = json.load(file)

        self.feature_names = tuple(artifact["feature_names"])

        if self.feature_names != FUSION_FEATURE_NAMES:
            raise ValueError("Fusion model feature ordering does not match.")

        self.scale = np.asarray(
            artifact["scaler_scale"], dtype=np.float64
        )
        self.coefficients = np.asarray(
            artifact["coefficients"], dtype=np.float64
        )

        expected_shape = (len(FUSION_FEATURE_NAMES),)

        if (
            self.scale.shape != expected_shape
            or self.coefficients.shape != expected_shape
        ):
            raise ValueError("Invalid fusion model parameter dimensions.")

        if (
            not np.isfinite(self.scale).all()
            or not np.isfinite(self.coefficients).all()
            or np.any(self.scale <= 0)
        ):
            raise ValueError("Invalid or non-finite fusion model parameters.")

        if artifact.get("scaler_with_mean") is not False:
            raise ValueError("Unexpected fusion scaler configuration.")

        self.model_name = artifact.get("model_name", "Fusion reconstruction")
        self.version = artifact.get("version", "unknown")

    def predict_proba(self, features_a, features_b):
        """Return [P(B preferred), P(A preferred)] for each pair."""

        a = np.asarray(features_a, dtype=np.float64)
        b = np.asarray(features_b, dtype=np.float64)

        if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
            raise ValueError("Feature inputs must have matching 2D shapes.")

        if a.shape[1] != len(self.feature_names):
            raise ValueError("Unexpected fusion feature count.")

        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Feature inputs contain non-finite values.")

        scaled_difference = (a - b) / self.scale
        logits = scaled_difference @ self.coefficients

        probabilities_a = np.empty_like(logits)
        positive = logits >= 0

        probabilities_a[positive] = (
            1.0 / (1.0 + np.exp(-logits[positive]))
        )

        exp_logits = np.exp(logits[~positive])
        probabilities_a[~positive] = (
            exp_logits / (1.0 + exp_logits)
        )

        return np.column_stack((1.0 - probabilities_a, probabilities_a))

    def predict(self, features_a, features_b):
        """Return 1 when A is preferred, otherwise 0."""
        probabilities = self.predict_proba(features_a, features_b)
        return (probabilities[:, 1] >= 0.5).astype(int)
