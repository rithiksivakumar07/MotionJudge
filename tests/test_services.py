import numpy as np
import pytest

from app.services import MotionJudgeService


@pytest.fixture
def service():
    return MotionJudgeService()


@pytest.mark.parametrize(
    ("model_name", "feature_count"),
    [("kinematic", 9), ("fusion", 18)],
)
def test_service_prediction(service, model_name, feature_count):
    a = np.ones(feature_count)
    b = np.zeros(feature_count)

    result = service.predict(model_name, a, b)

    assert result["predicted_preference"] in {"A", "B"}
    assert 0.0 <= result["probability_A"] <= 1.0
    assert 0.0 <= result["probability_B"] <= 1.0
    assert len(result["feature_contributions"]) == feature_count


def test_service_rejects_unknown_model(service):
    with pytest.raises(ValueError, match="Unknown model"):
        service.predict("unknown", np.zeros(9), np.zeros(9))


@pytest.mark.parametrize(
    ("model_name", "feature_count"),
    [("kinematic", 9), ("fusion", 18)],
)
def test_service_rejects_invalid_feature_count(
    service, model_name, feature_count
):
    with pytest.raises(ValueError, match="requires exactly"):
        service.predict(
            model_name,
            np.zeros(feature_count - 1),
            np.zeros(feature_count - 1),
        )


def test_service_rejects_non_finite_features(service):
    a = np.zeros(9)
    b = np.zeros(9)
    a[0] = np.nan

    with pytest.raises(ValueError, match="finite numbers"):
        service.predict("kinematic", a, b)