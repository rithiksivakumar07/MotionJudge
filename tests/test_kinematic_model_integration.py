import json
from pathlib import Path

import numpy as np

from motionjudge.models.inference import KinematicPreferenceInference


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "kinematic_baseline_v1"
    / "kinematic_baseline_v1.json"
)

SAMPLE_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "kinematic_baseline_v1"
    / "real_evaluation_sample.json"
)


def test_real_model_loads_and_predicts():
    inference = KinematicPreferenceInference(MODEL_PATH)

    with SAMPLE_PATH.open("r", encoding="utf-8") as file:
        sample = json.load(file)

    preferred = np.asarray(
        sample["preferred_features"], dtype=np.float64
    ).reshape(1, 9)

    rejected = np.asarray(
        sample["rejected_features"], dtype=np.float64
    ).reshape(1, 9)

    probabilities = inference.predict_proba(preferred, rejected)

    assert probabilities.shape == (1, 2)
    assert np.isfinite(probabilities).all()
    assert np.isclose(probabilities.sum(), 1.0)


def test_real_model_pair_reversal():
    inference = KinematicPreferenceInference(MODEL_PATH)

    with SAMPLE_PATH.open("r", encoding="utf-8") as file:
        sample = json.load(file)

    preferred = np.asarray(
        sample["preferred_features"], dtype=np.float64
    ).reshape(1, 9)

    rejected = np.asarray(
        sample["rejected_features"], dtype=np.float64
    ).reshape(1, 9)

    forward = inference.predict_proba(preferred, rejected)
    reverse = inference.predict_proba(rejected, preferred)

    assert np.allclose(forward[:, 0], reverse[:, 1], atol=1e-12)
    assert np.allclose(forward[:, 1], reverse[:, 0], atol=1e-12)
