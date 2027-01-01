import json
from pathlib import Path

import numpy as np
import pytest

from motionjudge.features.kinematic import KINEMATIC_FEATURE_NAMES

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

def create_kinematic_artifact(tmp_path, **overrides):
    artifact = {
        "feature_names": list(KINEMATIC_FEATURE_NAMES),
        "scaler_mean": [0.0] * 9,
        "scaler_scale": [1.0] * 9,
        "coefficients": [0.5] * 9,
    }
    artifact.update(overrides)

    path = tmp_path / "kinematic_test.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def test_kinematic_rejects_wrong_feature_order(tmp_path):
    names = list(KINEMATIC_FEATURE_NAMES)
    names[0], names[1] = names[1], names[0]

    path = create_kinematic_artifact(
        tmp_path, feature_names=names
    )

    with pytest.raises(ValueError, match="feature ordering"):
        KinematicPreferenceInference(path)


def test_kinematic_rejects_invalid_parameter_dimensions(tmp_path):
    path = create_kinematic_artifact(
        tmp_path, scaler_mean=[0.0] * 8
    )

    with pytest.raises(ValueError, match="parameter dimensions"):
        KinematicPreferenceInference(path)


def test_kinematic_rejects_non_finite_parameters(tmp_path):
    coefficients = [0.5] * 9
    coefficients[0] = float("nan")

    path = create_kinematic_artifact(
        tmp_path, coefficients=coefficients
    )

    with pytest.raises(ValueError, match="non-finite"):
        KinematicPreferenceInference(path)


def test_kinematic_rejects_zero_scale(tmp_path):
    scale = [1.0] * 9
    scale[0] = 0.0

    path = create_kinematic_artifact(
        tmp_path, scaler_scale=scale
    )

    with pytest.raises(ValueError, match="non-finite"):
        KinematicPreferenceInference(path)


def test_kinematic_rejects_mismatched_input_shapes(tmp_path):
    model = KinematicPreferenceInference(
        create_kinematic_artifact(tmp_path)
    )

    with pytest.raises(ValueError, match="matching 2D shapes"):
        model.predict_proba(np.zeros((2, 9)), np.zeros((3, 9)))


def test_kinematic_rejects_wrong_feature_count(tmp_path):
    model = KinematicPreferenceInference(
        create_kinematic_artifact(tmp_path)
    )

    with pytest.raises(ValueError, match="feature count"):
        model.predict_proba(np.zeros((2, 8)), np.zeros((2, 8)))


def test_kinematic_rejects_non_finite_inputs(tmp_path):
    model = KinematicPreferenceInference(
        create_kinematic_artifact(tmp_path)
    )

    a = np.zeros((2, 9))
    b = np.zeros((2, 9))
    a[0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        model.predict_proba(a, b)

def test_kinematic_negative_logit_probability(tmp_path):
    model = KinematicPreferenceInference(
        create_kinematic_artifact(tmp_path)
    )

    a = np.zeros((1, 9))
    b = np.ones((1, 9))

    probabilities = model.predict_proba(a, b)

    assert probabilities.shape == (1, 2)
    assert probabilities[0, 1] < 0.5
    assert probabilities[0, 0] > 0.5
    assert np.isclose(probabilities.sum(), 1.0)

def test_kinematic_predict_returns_binary_labels(tmp_path):
    model = KinematicPreferenceInference(
        create_kinematic_artifact(tmp_path)
    )

    a = np.ones((2, 9))
    b = np.zeros((2, 9))

    predictions = model.predict(a, b)

    assert predictions.shape == (2,)
    assert predictions.dtype == int
    assert np.all(np.isin(predictions, [0, 1]))
    np.testing.assert_array_equal(predictions, [1, 1])