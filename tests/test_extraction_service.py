import numpy as np
import pytest

from app.extraction_service import MotionExtractionService
from motionjudge.features.kinematic import KINEMATIC_FEATURE_NAMES
from motionjudge.features.multimodal import (
    MULTIMODAL_FEATURE_NAMES,
)


@pytest.fixture
def extractor():
    return MotionExtractionService()


@pytest.fixture
def valid_motion():
    return np.zeros((60, 25, 3), dtype=np.float32)


def save_motion(path, motion):
    np.save(path, motion)
    return path


def test_load_valid_motion(extractor, tmp_path, valid_motion):
    path = save_motion(tmp_path / "motion.npy", valid_motion)

    result = extractor.load_motion(path)

    np.testing.assert_array_equal(result, valid_motion)


def test_load_motion_rejects_wrong_extension(extractor, tmp_path):
    path = tmp_path / "motion.txt"
    path.write_text("invalid")

    with pytest.raises(ValueError, match="\\.npy"):
        extractor.load_motion(path)


def test_load_motion_rejects_corrupted_file(extractor, tmp_path):
    path = tmp_path / "corrupted.npy"
    path.write_bytes(b"not a valid numpy file")

    with pytest.raises(ValueError, match="Unable to load"):
        extractor.load_motion(path)


def test_load_motion_rejects_invalid_shape(
    extractor, tmp_path, valid_motion
):
    path = save_motion(
        tmp_path / "wrong_shape.npy",
        np.zeros((10, 25, 3)),
    )

    with pytest.raises(ValueError, match="Expected shape"):
        extractor.load_motion(path)


def test_load_motion_rejects_non_finite_values(extractor, tmp_path):
    motion = np.zeros((60, 25, 3), dtype=np.float32)
    motion[0, 0, 0] = np.nan
    path = save_motion(tmp_path / "nan_motion.npy", motion)

    with pytest.raises(ValueError, match="NaN or infinite"):
        extractor.load_motion(path)


def test_kinematic_extraction_returns_nine_features(
    extractor, tmp_path, valid_motion, monkeypatch
):
    import app.extraction_service as module

    expected = {
        name: float(index)
        for index, name in enumerate(KINEMATIC_FEATURE_NAMES)
    }

    monkeypatch.setattr(
        module,
        "extract_kinematic_features",
        lambda motion: expected,
    )

    path = save_motion(tmp_path / "motion.npy", valid_motion)
    result = extractor.extract_kinematic(path)

    assert result.shape == (9,)
    np.testing.assert_array_equal(result, np.arange(9, dtype=float))


def test_kinematic_extraction_rejects_wrong_feature_order(
    extractor, tmp_path, valid_motion, monkeypatch
):
    import app.extraction_service as module

    wrong_features = {
        name: 1.0
        for name in reversed(KINEMATIC_FEATURE_NAMES)
    }

    monkeypatch.setattr(
        module,
        "extract_kinematic_features",
        lambda motion: wrong_features,
    )

    path = save_motion(tmp_path / "motion.npy", valid_motion)

    with pytest.raises(ValueError, match="feature ordering"):
        extractor.extract_kinematic(path)


def test_kinematic_extraction_rejects_non_finite_output(
    extractor, tmp_path, valid_motion, monkeypatch
):
    import app.extraction_service as module

    features = {
        name: 1.0
        for name in KINEMATIC_FEATURE_NAMES
    }
    features[KINEMATIC_FEATURE_NAMES[0]] = np.nan

    monkeypatch.setattr(
        module,
        "extract_kinematic_features",
        lambda motion: features,
    )

    path = save_motion(tmp_path / "motion.npy", valid_motion)

    with pytest.raises(ValueError, match="Invalid kinematic"):
        extractor.extract_kinematic(path)


def test_fusion_extraction_returns_eighteen_features(
    extractor, tmp_path, valid_motion, monkeypatch
):
    import app.extraction_service as module

    expected = {
        name: float(index)
        for index, name in enumerate(MULTIMODAL_FEATURE_NAMES)
    }

    monkeypatch.setattr(
        module,
        "extract_multimodal_features",
        lambda video, motion: expected,
    )

    motion_path = save_motion(tmp_path / "motion.npy", valid_motion)
    video_path = tmp_path / "motion.mp4"
    video_path.write_bytes(b"test video")

    result = extractor.extract_fusion(motion_path, video_path)

    assert result.shape == (18,)
    np.testing.assert_array_equal(result, np.arange(18, dtype=float))


def test_fusion_rejects_invalid_video_extension(
    extractor, tmp_path, valid_motion
):
    motion_path = save_motion(tmp_path / "motion.npy", valid_motion)
    video_path = tmp_path / "motion.txt"
    video_path.write_text("invalid")

    with pytest.raises(ValueError, match="valid MP4"):
        extractor.extract_fusion(motion_path, video_path)


def test_fusion_rejects_missing_video(
    extractor, tmp_path, valid_motion
):
    motion_path = save_motion(tmp_path / "motion.npy", valid_motion)

    with pytest.raises(ValueError, match="valid MP4"):
        extractor.extract_fusion(
            motion_path,
            tmp_path / "missing.mp4",
        )


def test_fusion_rejects_wrong_feature_order(
    extractor, tmp_path, valid_motion, monkeypatch
):
    import app.extraction_service as module

    wrong_features = {
        name: 1.0
        for name in reversed(MULTIMODAL_FEATURE_NAMES)
    }

    monkeypatch.setattr(
        module,
        "extract_multimodal_features",
        lambda video, motion: wrong_features,
    )

    motion_path = save_motion(tmp_path / "motion.npy", valid_motion)
    video_path = tmp_path / "motion.mp4"
    video_path.write_bytes(b"test video")

    with pytest.raises(ValueError, match="feature ordering"):
        extractor.extract_fusion(motion_path, video_path)


def test_fusion_rejects_non_finite_output(
    extractor, tmp_path, valid_motion, monkeypatch
):
    import app.extraction_service as module

    features = {
        name: 1.0
        for name in MULTIMODAL_FEATURE_NAMES
    }
    features[MULTIMODAL_FEATURE_NAMES[0]] = np.nan

    monkeypatch.setattr(
        module,
        "extract_multimodal_features",
        lambda video, motion: features,
    )

    motion_path = save_motion(tmp_path / "motion.npy", valid_motion)
    video_path = tmp_path / "motion.mp4"
    video_path.write_bytes(b"test video")

    with pytest.raises(ValueError, match="non-finite values"):
        extractor.extract_fusion(motion_path, video_path)

def test_fusion_rejects_invalid_vector_shape(
    extractor, tmp_path, valid_motion, monkeypatch
):
    import app.extraction_service as module

    features = {
        name: 1.0
        for name in MULTIMODAL_FEATURE_NAMES
    }

    monkeypatch.setattr(
        module,
        "extract_multimodal_features",
        lambda video, motion: features,
    )

    monkeypatch.setattr(
        module,
        "build_multimodal_feature_vector",
        lambda features: np.zeros(17),
    )

    motion_path = save_motion(tmp_path / "motion.npy", valid_motion)
    video_path = tmp_path / "motion.mp4"
    video_path.write_bytes(b"test video")

    with pytest.raises(ValueError, match="Invalid multimodal feature vector"):
        extractor.extract_fusion(motion_path, video_path)