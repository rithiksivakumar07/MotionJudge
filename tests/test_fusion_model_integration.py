import numpy as np
import pytest
import json

from motionjudge.models.fusion_inference import (
    FusionPreferenceInference,
    FUSION_FEATURE_NAMES,
)


MODEL_PATH = (
    "artifacts/models/fusion_reconstruction_v1/"
    "fusion_reconstruction_v1.json"
)


@pytest.fixture
def model():
    return FusionPreferenceInference(MODEL_PATH)


def test_real_fusion_model_loads(model):
    assert len(model.feature_names) == 18
    assert model.feature_names == FUSION_FEATURE_NAMES
    assert model.coefficients.shape == (18,)
    assert model.scale.shape == (18,)


def test_real_fusion_model_predicts(model):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(10, 18))
    b = rng.normal(size=(10, 18))

    probabilities = model.predict_proba(a, b)
    predictions = model.predict(a, b)

    assert probabilities.shape == (10, 2)
    assert predictions.shape == (10,)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-12,
    )


def test_fusion_pair_reversal_symmetry(model):
    rng = np.random.default_rng(123)
    a = rng.normal(size=(10, 18))
    b = rng.normal(size=(10, 18))

    forward = model.predict_proba(a, b)
    reversed_result = model.predict_proba(b, a)

    np.testing.assert_allclose(
        forward[:, 0],
        reversed_result[:, 1],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        forward[:, 1],
        reversed_result[:, 0],
        atol=1e-12,
    )


def test_fusion_rejects_wrong_feature_count(model):
    a = np.zeros((2, 17))
    b = np.zeros((2, 17))

    with pytest.raises(ValueError, match="feature count"):
        model.predict_proba(a, b)


def test_fusion_rejects_non_finite_inputs(model):
    a = np.zeros((2, 18))
    b = np.zeros((2, 18))
    b[0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        model.predict_proba(a, b)


def test_fusion_rejects_mismatched_shapes(model):
    a = np.zeros((2, 18))
    b = np.zeros((3, 18))

    with pytest.raises(ValueError, match="matching 2D shapes"):
        model.predict_proba(a, b)

def create_fusion_artifact(model, tmp_path, **overrides):
    artifact = {
        "feature_names": list(model.feature_names),
        "scaler_scale": model.scale.tolist(),
        "coefficients": model.coefficients.tolist(),
        "scaler_with_mean": False,
    }
    artifact.update(overrides)

    path = tmp_path / "fusion_test.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def test_fusion_rejects_wrong_feature_order(model, tmp_path):
    names = list(model.feature_names)
    names[0], names[1] = names[1], names[0]

    path = create_fusion_artifact(
        model, tmp_path, feature_names=names
    )

    with pytest.raises(ValueError, match="feature ordering"):
        FusionPreferenceInference(path)


def test_fusion_rejects_invalid_parameter_dimensions(model, tmp_path):
    path = create_fusion_artifact(
        model,
        tmp_path,
        scaler_scale=[1.0] * 17,
    )

    with pytest.raises(ValueError, match="parameter dimensions"):
        FusionPreferenceInference(path)


def test_fusion_rejects_non_finite_parameters(model, tmp_path):
    coefficients = model.coefficients.tolist()
    coefficients[0] = float("nan")

    path = create_fusion_artifact(
        model,
        tmp_path,
        coefficients=coefficients,
    )

    with pytest.raises(ValueError, match="non-finite"):
        FusionPreferenceInference(path)


def test_fusion_rejects_unexpected_scaler_configuration(model, tmp_path):
    path = create_fusion_artifact(
        model,
        tmp_path,
        scaler_with_mean=True,
    )

    with pytest.raises(ValueError, match="scaler configuration"):
        FusionPreferenceInference(path)