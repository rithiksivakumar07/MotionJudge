import json

import numpy as np
import pytest

from motionjudge.features.kinematic import KINEMATIC_FEATURE_NAMES
from motionjudge.models.explainability import PreferenceExplainer


@pytest.fixture
def explainer_model(tmp_path):
    artifact = {
        "model_name": "Test Kinematic Model",
        "feature_names": list(KINEMATIC_FEATURE_NAMES),
        "scaler_mean": [0.0] * 9,
        "scaler_scale": [1.0] * 9,
        "coefficients": [0.5] * 9,
        "intercept": 0.0,
    }

    path = tmp_path / "test_model.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    return PreferenceExplainer(path)


def test_explanation_probability_output(explainer_model):
    a = np.ones(9)
    b = np.zeros(9)

    result = explainer_model.explain(a, b)

    assert 0.0 <= result["probability_A"] <= 1.0
    assert 0.0 <= result["probability_B"] <= 1.0
    assert np.isclose(
        result["probability_A"] + result["probability_B"], 1.0
    )


def test_contributions_reconstruct_logit(explainer_model):
    a = np.ones(9)
    b = np.zeros(9)

    result = explainer_model.explain(a, b)

    assert np.isclose(
        result["contribution_sum"], result["logit"]
    )
    assert np.isclose(result["reconstruction_error"], 0.0)


def test_reversal_symmetry(explainer_model):
    a = np.ones(9)
    b = np.zeros(9)

    forward = explainer_model.explain(a, b)
    reverse = explainer_model.explain(b, a)

    assert np.isclose(
        forward["probability_A"], reverse["probability_B"]
    )
    assert np.isclose(
        forward["probability_B"], reverse["probability_A"]
    )
    assert np.isclose(forward["logit"], -reverse["logit"])


def test_feature_contributions_are_ranked(explainer_model):
    result = explainer_model.explain(
        np.arange(1, 10, dtype=float),
        np.zeros(9),
    )

    contributions = [
        abs(item["contribution"])
        for item in result["feature_contributions"]
    ]

    assert contributions == sorted(contributions, reverse=True)


def test_feature_contribution_direction(explainer_model):
    result = explainer_model.explain(
        np.ones(9),
        np.zeros(9),
    )

    assert all(
        item["direction"] == "supports_A"
        for item in result["feature_contributions"]
    )


def test_invalid_feature_shape(explainer_model):
    with pytest.raises(ValueError):
        explainer_model.explain(np.zeros(8), np.zeros(8))


def test_non_finite_features(explainer_model):
    a = np.zeros(9)
    b = np.zeros(9)
    a[0] = np.nan

    with pytest.raises(ValueError):
        explainer_model.explain(a, b)


def test_invalid_model_scale(tmp_path):
    artifact = {
        "feature_names": list(KINEMATIC_FEATURE_NAMES),
        "scaler_scale": [0.0] * 9,
        "coefficients": [0.5] * 9,
    }

    path = tmp_path / "invalid_model.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError):
        PreferenceExplainer(path)


def test_real_kinematic_artifact():
    explainer = PreferenceExplainer(
        "artifacts/models/kinematic_baseline_v1/kinematic_baseline_v1.json"
    )

    assert len(explainer.feature_names) == 9


def test_real_fusion_artifact():
    explainer = PreferenceExplainer(
        "artifacts/models/fusion_reconstruction_v1/fusion_reconstruction_v1.json"
    )

    assert len(explainer.feature_names) == 18

def test_empty_model_feature_names(tmp_path):
    artifact = {
        "feature_names": [],
        "scaler_scale": [],
        "coefficients": [],
    }

    path = tmp_path / "empty_features.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="no feature names"):
        PreferenceExplainer(path)


def test_invalid_model_parameter_dimensions(tmp_path):
    artifact = {
        "feature_names": list(KINEMATIC_FEATURE_NAMES),
        "scaler_scale": [1.0] * 8,
        "coefficients": [0.5] * 9,
        "scaler_mean": [0.0] * 9,
    }

    path = tmp_path / "invalid_dimensions.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(ValueError, match="parameter dimensions"):
        PreferenceExplainer(path)