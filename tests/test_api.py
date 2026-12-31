import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "kinematic" in response.json()["available_models"]
    assert "fusion" in response.json()["available_models"]


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@pytest.mark.parametrize(
    ("model", "feature_count"),
    [
        ("kinematic", 9),
        ("fusion", 18),
    ],
)
def test_prediction_endpoint(model, feature_count):
    response = client.post(
        "/predict",
        json={
            "model": model,
            "features_a": [1.0] * feature_count,
            "features_b": [0.5] * feature_count,
        },
    )

    assert response.status_code == 200

    result = response.json()
    assert result["predicted_preference"] in {"A", "B"}
    assert 0.0 <= result["probability_A"] <= 1.0
    assert 0.0 <= result["probability_B"] <= 1.0
    assert len(result["feature_contributions"]) == feature_count


def test_invalid_feature_count():
    response = client.post(
        "/predict",
        json={
            "model": "kinematic",
            "features_a": [1.0] * 18,
            "features_b": [0.5] * 18,
        },
    )

    assert response.status_code == 422


def test_non_finite_input_rejected():
    from pydantic import ValidationError
    from app.schemas import PredictionRequest

    with pytest.raises(ValidationError):
        PredictionRequest(
            model="kinematic",
            features_a=[float("nan")] + [1.0] * 8,
            features_b=[0.5] * 9,
        )