import io

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.extraction_service import extraction_service
from app.services import service


client = TestClient(app)


def npy_bytes():
    buffer = io.BytesIO()
    np.save(buffer, np.zeros((60, 25, 3), dtype=np.float32))
    return buffer.getvalue()


def fake_prediction(model, features_a, features_b):
    return {
        "model_name": "Test Model",
        "predicted_preference": "A",
        "probability_A": 0.8,
        "probability_B": 0.2,
        "logit": 1.386,
        "feature_contributions": [],
    }


def test_kinematic_upload(monkeypatch):
    monkeypatch.setattr(
        extraction_service,
        "extract_kinematic",
        lambda path: np.zeros(9),
    )
    monkeypatch.setattr(service, "predict", fake_prediction)

    response = client.post(
        "/predict/upload",
        data={"model": "kinematic"},
        files={
            "motion_a": ("a.npy", npy_bytes(), "application/octet-stream"),
            "motion_b": ("b.npy", npy_bytes(), "application/octet-stream"),
        },
    )

    assert response.status_code == 200
    assert response.json()["predicted_preference"] == "A"


def test_fusion_upload(monkeypatch):
    monkeypatch.setattr(
        extraction_service,
        "extract_fusion",
        lambda motion_path, video_path: np.zeros(18),
    )
    monkeypatch.setattr(service, "predict", fake_prediction)

    response = client.post(
        "/predict/upload",
        data={"model": "fusion"},
        files={
            "motion_a": ("a.npy", npy_bytes(), "application/octet-stream"),
            "motion_b": ("b.npy", npy_bytes(), "application/octet-stream"),
            "video_a": ("a.mp4", b"test video", "video/mp4"),
            "video_b": ("b.mp4", b"test video", "video/mp4"),
        },
    )

    assert response.status_code == 200
    assert response.json()["predicted_preference"] == "A"


def test_fusion_requires_both_videos():
    response = client.post(
        "/predict/upload",
        data={"model": "fusion"},
        files={
            "motion_a": ("a.npy", npy_bytes(), "application/octet-stream"),
            "motion_b": ("b.npy", npy_bytes(), "application/octet-stream"),
        },
    )

    assert response.status_code == 422


def test_invalid_model_rejected():
    response = client.post(
        "/predict/upload",
        data={"model": "invalid"},
        files={
            "motion_a": ("a.npy", npy_bytes(), "application/octet-stream"),
            "motion_b": ("b.npy", npy_bytes(), "application/octet-stream"),
        },
    )

    assert response.status_code == 422


def test_invalid_motion_extension_rejected():
    response = client.post(
        "/predict/upload",
        data={"model": "kinematic"},
        files={
            "motion_a": ("a.txt", b"invalid", "text/plain"),
            "motion_b": ("b.npy", npy_bytes(), "application/octet-stream"),
        },
    )

    assert response.status_code == 422

def test_empty_motion_upload_rejected():
    response = client.post(
        "/predict/upload",
        data={"model": "kinematic"},
        files={
            "motion_a": ("a.npy", b"", "application/octet-stream"),
            "motion_b": ("b.npy", npy_bytes(), "application/octet-stream"),
        },
    )

    assert response.status_code == 422
    assert "cannot be empty" in response.json()["detail"]


def test_oversized_motion_upload_rejected(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "MAX_UPLOAD_BYTES", 10)

    response = client.post(
        "/predict/upload",
        data={"model": "kinematic"},
        files={
            "motion_a": ("a.npy", b"A" * 11, "application/octet-stream"),
            "motion_b": ("b.npy", npy_bytes(), "application/octet-stream"),
        },
    )

    assert response.status_code == 422
    assert "100 MB or smaller" in response.json()["detail"]
