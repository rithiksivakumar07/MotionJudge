import json

import numpy as np
import pytest

from motionjudge.features.kinematic import KINEMATIC_FEATURE_NAMES
from motionjudge.models.inference import KinematicPreferenceInference


@pytest.fixture
def inference_model(tmp_path):
    artifact = {
        "feature_names": list(KINEMATIC_FEATURE_NAMES),
        "scaler_mean": [0.0] * 9,
        "scaler_scale": [1.0] * 9,
        "coefficients": [0.5] * 9,
    }

    path = tmp_path / "test_model.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    return KinematicPreferenceInference(path)


def test_probability_output_shape(inference_model):
    a = np.ones((3, 9))
    b = np.zeros((3, 9))

    probabilities = inference_model.predict_proba(a, b)

    assert probabilities.shape == (3, 2)


def test_probabilities_sum_to_one(inference_model):
    a = np.ones((2, 9))
    b = np.zeros((2, 9))

    probabilities = inference_model.predict_proba(a, b)

    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_reversal_symmetry(inference_model):
    a = np.ones((2, 9))
    b = np.zeros((2, 9))

    forward = inference_model.predict_proba(a, b)
    reverse = inference_model.predict_proba(b, a)

    assert np.allclose(forward[:, 1], reverse[:, 0])


def test_invalid_feature_shape(inference_model):
    with pytest.raises(ValueError):
        inference_model.predict_proba(np.zeros((2, 8)), np.zeros((2, 8)))


def test_non_finite_features(inference_model):
    a = np.zeros((1, 9))
    b = np.zeros((1, 9))
    a[0, 0] = np.nan

    with pytest.raises(ValueError):
        inference_model.predict_proba(a, b)


def test_invalid_scaler_artifact(tmp_path):
    artifact = {
        "feature_names": list(KINEMATIC_FEATURE_NAMES),
        "scaler_mean": [0.0] * 9,
        "scaler_scale": [0.0] * 9,
        "coefficients": [0.5] * 9,
    }

    path = tmp_path / "invalid_model.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError):
        KinematicPreferenceInference(path)
