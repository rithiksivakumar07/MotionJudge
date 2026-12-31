from pathlib import Path

import numpy as np

from motionjudge.models.inference import KinematicPreferenceInference
from motionjudge.models.fusion_inference import FusionPreferenceInference
from motionjudge.models.explainability import PreferenceExplainer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"


class MotionJudgeService:
    """Coordinate model inference and feature-level explanations."""

    def __init__(self):
        kinematic_path = (
            MODEL_DIR / "kinematic_baseline_v1"
            / "kinematic_baseline_v1.json"
        )
        fusion_path = (
            MODEL_DIR / "fusion_reconstruction_v1"
            / "fusion_reconstruction_v1.json"
        )

        self.models = {
            "kinematic": KinematicPreferenceInference(kinematic_path),
            "fusion": FusionPreferenceInference(fusion_path),
        }

        self.explainers = {
            "kinematic": PreferenceExplainer(kinematic_path),
            "fusion": PreferenceExplainer(fusion_path),
        }

    def predict(self, model_name, features_a, features_b):
        if model_name not in self.models:
            raise ValueError("Unknown model selection.")

        model = self.models[model_name]
        explainer = self.explainers[model_name]

        a = np.asarray(features_a, dtype=np.float64)
        b = np.asarray(features_b, dtype=np.float64)

        expected_count = len(model.feature_names)

        if a.shape != (expected_count,) or b.shape != (expected_count,):
            raise ValueError(
                f"{model_name} model requires exactly "
                f"{expected_count} features per motion."
            )

        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Feature inputs must contain finite numbers.")

        probabilities = model.predict_proba(
            a.reshape(1, -1),
            b.reshape(1, -1),
        )[0]

        explanation = explainer.explain(a, b)

        return {
            "model_name": explanation["model_name"],
            "predicted_preference": (
                "A" if probabilities[1] >= 0.5 else "B"
            ),
            "probability_A": float(probabilities[1]),
            "probability_B": float(probabilities[0]),
            "logit": explanation["logit"],
            "feature_contributions": (
                explanation["feature_contributions"]
            ),
        }


service = MotionJudgeService()
