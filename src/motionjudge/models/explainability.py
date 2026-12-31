"""Feature-level explanations for exported MotionJudge preference models."""

import json
from pathlib import Path

import numpy as np


class PreferenceExplainer:
    """Explain linear logistic preference predictions using feature contributions."""

    def __init__(self, artifact_path: str | Path):
        with Path(artifact_path).open("r", encoding="utf-8") as file:
            artifact = json.load(file)

        self.feature_names = tuple(artifact["feature_names"])
        self.scale = np.asarray(
            artifact["scaler_scale"], dtype=np.float64
        )
        self.coefficients = np.asarray(
            artifact["coefficients"], dtype=np.float64
        )
        self.mean = np.asarray(
            artifact.get("scaler_mean", np.zeros(len(self.feature_names))),
            dtype=np.float64,
        )
        self.intercept = float(artifact.get("intercept", 0.0))

        expected_shape = (len(self.feature_names),)

        if not self.feature_names:
            raise ValueError("Model has no feature names.")

        if (
            self.scale.shape != expected_shape
            or self.coefficients.shape != expected_shape
            or self.mean.shape != expected_shape
        ):
            raise ValueError("Invalid model parameter dimensions.")

        if (
            not np.isfinite(self.scale).all()
            or not np.isfinite(self.coefficients).all()
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.intercept)
            or np.any(self.scale <= 0)
        ):
            raise ValueError("Invalid or non-finite model parameters.")

        self.model_name = artifact.get("model_name", "MotionJudge model")

    @staticmethod
    def _sigmoid(logit):
        """Numerically stable sigmoid."""
        if logit >= 0:
            return float(1.0 / (1.0 + np.exp(-logit)))

        exp_logit = np.exp(logit)
        return float(exp_logit / (1.0 + exp_logit))

    def explain(self, features_a, features_b):
        """Explain why the model favours A or B.

        Returns feature contributions in logit space.
        Positive contributions support A; negative contributions support B.
        """
        a = np.asarray(features_a, dtype=np.float64)
        b = np.asarray(features_b, dtype=np.float64)

        expected_shape = (len(self.feature_names),)

        if a.shape != expected_shape or b.shape != expected_shape:
            raise ValueError("Each input must match the model feature count.")

        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Feature inputs contain non-finite values.")

        difference = a - b
        scaled_difference = difference / self.scale

        # The mean cancels for pairwise differences.
        contributions = scaled_difference * self.coefficients
        logit = float(self.intercept + contributions.sum())

        probability_a = self._sigmoid(logit)
        probability_b = 1.0 - probability_a

        feature_results = []

        for name, raw_difference, contribution in zip(
            self.feature_names, difference, contributions
        ):
            feature_results.append({
                "feature": name,
                "raw_difference": float(raw_difference),
                "contribution": float(contribution),
                "direction": (
                    "supports_A" if contribution > 0
                    else "supports_B" if contribution < 0
                    else "neutral"
                ),
            })

        feature_results.sort(
            key=lambda item: abs(item["contribution"]),
            reverse=True,
        )

        return {
            "model_name": self.model_name,
            "logit": logit,
            "probability_A": probability_a,
            "probability_B": probability_b,
            "predicted_preference": (
                "A" if probability_a >= 0.5 else "B"
            ),
            "feature_contributions": feature_results,
            "contribution_sum": float(contributions.sum()),
            "reconstruction_error": float(
                logit - self.intercept - contributions.sum()
            ),
        }
