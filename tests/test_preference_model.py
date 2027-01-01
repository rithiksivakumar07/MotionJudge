import numpy as np
import pytest

from motionjudge.models.preference import KinematicPreferenceModel
from motionjudge.features.kinematic import KINEMATIC_FEATURE_NAMES


@pytest.fixture
def training_data():
    rng = np.random.default_rng(42)

    features_a = rng.normal(size=(40, 9))
    features_b = rng.normal(size=(40, 9))

    labels = (
        (features_a[:, 0] - features_b[:, 0]) > 0
    ).astype(int)

    return features_a, features_b, labels


def test_model_rejects_non_positive_c():
    with pytest.raises(ValueError, match="C must be positive"):
        KinematicPreferenceModel(c=0)


def test_model_initially_unfitted():
    model = KinematicPreferenceModel()
    assert model.is_fitted is False


def test_prediction_before_fit_is_rejected(training_data):
    model = KinematicPreferenceModel()
    a, b, _ = training_data

    with pytest.raises(RuntimeError, match="must be fitted"):
        model.predict_proba(a, b)


def test_model_fits_successfully(training_data):
    a, b, labels = training_data

    model = KinematicPreferenceModel()
    result = model.fit(a, b, labels)

    assert result is model
    assert model.is_fitted is True


def test_model_predicts_valid_probabilities(training_data):
    a, b, labels = training_data

    model = KinematicPreferenceModel().fit(a, b, labels)
    probabilities = model.predict_proba(a, b)

    assert probabilities.shape == (40, 2)
    assert np.all(np.isfinite(probabilities))
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_model_predict_returns_binary_labels(training_data):
    a, b, labels = training_data

    model = KinematicPreferenceModel().fit(a, b, labels)
    predictions = model.predict(a, b)

    assert predictions.shape == (40,)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_pair_reversal_probability_symmetry(training_data):
    a, b, labels = training_data

    model = KinematicPreferenceModel().fit(a, b, labels)

    forward = model.predict_proba(a, b)
    reverse = model.predict_proba(b, a)

    assert np.allclose(forward[:, 0], reverse[:, 1])
    assert np.allclose(forward[:, 1], reverse[:, 0])


def test_model_rejects_mismatched_shapes(training_data):
    a, b, labels = training_data
    model = KinematicPreferenceModel()

    with pytest.raises(ValueError, match="identical shapes"):
        model.fit(a, b[:, :-1], labels)


def test_model_rejects_invalid_feature_count(training_data):
    a, b, labels = training_data
    model = KinematicPreferenceModel()

    with pytest.raises(ValueError, match="feature count"):
        model.fit(a[:, :-1], b[:, :-1], labels)


def test_model_rejects_single_preference_class(training_data):
    a, b, labels = training_data
    labels[:] = 1

    with pytest.raises(ValueError, match="both preference classes"):
        KinematicPreferenceModel().fit(a, b, labels)


def test_model_rejects_invalid_labels(training_data):
    a, b, labels = training_data
    labels[0] = 2

    with pytest.raises(ValueError, match="only 0 and 1"):
        KinematicPreferenceModel().fit(a, b, labels)


def test_model_rejects_empty_training_data():
    a = np.empty((0, 9))
    b = np.empty((0, 9))
    labels = np.array([])

    with pytest.raises(ValueError, match="At least one"):
        KinematicPreferenceModel().fit(a, b, labels)


def test_model_rejects_non_finite_features(training_data):
    a, b, labels = training_data
    a[0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        KinematicPreferenceModel().fit(a, b, labels)


def test_model_rejects_non_2d_inputs(training_data):
    a, b, labels = training_data

    with pytest.raises(ValueError, match="two-dimensional"):
        KinematicPreferenceModel().fit(a[0], b[0], labels[:1])


def test_prediction_rejects_invalid_feature_count(training_data):
    a, b, labels = training_data
    model = KinematicPreferenceModel().fit(a, b, labels)

    with pytest.raises(ValueError, match="feature count"):
        model.predict_proba(a[:, :-1], b[:, :-1])


def test_prediction_rejects_non_finite_features(training_data):
    a, b, labels = training_data
    model = KinematicPreferenceModel().fit(a, b, labels)

    invalid_a = a.copy()
    invalid_a[0, 0] = np.inf

    with pytest.raises(ValueError, match="non-finite"):
        model.predict_proba(invalid_a, b)


def test_prediction_rejects_mismatched_shapes(training_data):
    a, b, labels = training_data
    model = KinematicPreferenceModel().fit(a, b, labels)

    with pytest.raises(ValueError, match="identical shapes"):
        model.predict_proba(a, b[:, :-1])
