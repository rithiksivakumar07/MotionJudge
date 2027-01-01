import csv
import hashlib

import numpy as np
import pytest
from motionjudge.evaluation import batch_inference as batch_module

from motionjudge.evaluation.batch_inference import (
    verify_dataset,
    contribution_values,
    build_model_results,
    write_csv,
)


def make_motion(value=0.0):
    return np.full((60, 25, 3), value, dtype=np.float32)


def make_manifest(motion_a, motion_b):
    return [{
        "training_pair_id": "pair_001",
        "preferred_sha256": hashlib.sha256(
            motion_a.tobytes()
        ).hexdigest(),
        "rejected_sha256": hashlib.sha256(
            motion_b.tobytes()
        ).hexdigest(),
    }]


def test_verify_valid_dataset():
    a = make_motion(1)
    b = make_motion(2)
    manifest = make_manifest(a, b)

    class Archive:
        files = ["pair_001_preferred", "pair_001_rejected"]

        def __getitem__(self, key):
            return {
                "pair_001_preferred": a,
                "pair_001_rejected": b,
            }[key]

    assert verify_dataset(Archive(), manifest) == 1


def test_verify_rejects_duplicate_pair_ids():
    manifest = [
        {"training_pair_id": "pair_001"},
        {"training_pair_id": "pair_001"},
    ]

    class Archive:
        files = []

    with pytest.raises(ValueError, match="duplicate"):
        verify_dataset(Archive(), manifest)


def test_verify_rejects_missing_sequence():
    manifest = [{
        "training_pair_id": "pair_001",
    }]

    class Archive:
        files = []

    with pytest.raises(ValueError, match="Missing archive"):
        verify_dataset(Archive(), manifest)


def test_verify_rejects_wrong_shape():
    motion = np.zeros((10, 25, 3), dtype=np.float32)
    other = make_motion(2)
    manifest = make_manifest(motion, other)

    class Archive:
        files = ["pair_001_preferred", "pair_001_rejected"]

        def __getitem__(self, key):
            return {
                "pair_001_preferred": motion,
                "pair_001_rejected": other,
            }[key]

    with pytest.raises(ValueError, match="Unexpected motion shape"):
        verify_dataset(Archive(), manifest)


def test_verify_rejects_hash_mismatch():
    a = make_motion(1)
    b = make_motion(2)
    manifest = make_manifest(a, b)
    manifest[0]["preferred_sha256"] = "incorrect"

    class Archive:
        files = ["pair_001_preferred", "pair_001_rejected"]

        def __getitem__(self, key):
            return {
                "pair_001_preferred": a,
                "pair_001_rejected": b,
            }[key]

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_dataset(Archive(), manifest)


def test_verify_rejects_extra_archive_keys():
    a = make_motion(1)
    b = make_motion(2)
    manifest = make_manifest(a, b)

    class Archive:
        files = [
            "pair_001_preferred",
            "pair_001_rejected",
            "unexpected",
        ]

        def __getitem__(self, key):
            return {
                "pair_001_preferred": a,
                "pair_001_rejected": b,
            }[key]

    with pytest.raises(ValueError, match="exactly match"):
        verify_dataset(Archive(), manifest)


def test_contribution_values():
    a = np.array([[3.0, 5.0]])
    b = np.array([[1.0, 2.0]])
    scale = np.array([2.0, 1.0])
    coefficients = np.array([4.0, 3.0])

    result = contribution_values(a, b, scale, coefficients)

    np.testing.assert_allclose(result, [[4.0, 9.0]])


class FakeModel:
    scale = np.ones(2)
    coefficients = np.array([2.0, 3.0])

    def predict_proba(self, a, b):
        return np.array([[0.2, 0.8], [0.7, 0.3]])

    def predict(self, a, b):
        return np.array([1, 0])


def test_build_model_results():
    a = np.array([[2.0, 3.0], [4.0, 5.0]])
    b = np.zeros((2, 2))

    results = build_model_results(
        FakeModel(),
        a,
        b,
        ["feature_1", "feature_2"],
    )

    assert len(results) == 2
    assert results[0]["prediction"] == "A"
    assert results[1]["prediction"] == "B"
    assert results[0]["probability_a"] == 0.8
    assert results[0]["probability_b"] == 0.2
    assert results[0]["logit_a"] == 13.0
    assert results[0]["contributions"] == {
        "feature_1": 4.0,
        "feature_2": 9.0,
    }


def test_write_csv(tmp_path):
    path = tmp_path / "results.csv"
    rows = [
        {"pair_id": "pair_001", "prediction": "A"},
        {"pair_id": "pair_002", "prediction": "B"},
    ]

    write_csv(path, rows)

    with path.open(encoding="utf-8", newline="") as file:
        result = list(csv.DictReader(file))

    assert len(result) == 2
    assert result[0]["prediction"] == "A"
    assert result[1]["prediction"] == "B"


def test_write_csv_empty_rows(tmp_path):
    path = tmp_path / "empty.csv"

    write_csv(path, [])

    assert not path.exists()

def test_verify_rejects_non_numeric_sequence():
    motion_a = np.full((60, 25, 3), "x", dtype="<U1")
    motion_b = make_motion(2)

    manifest = make_manifest(motion_a, motion_b)

    class Archive:
        files = ["pair_001_preferred", "pair_001_rejected"]

        def __getitem__(self, key):
            return {
                "pair_001_preferred": motion_a,
                "pair_001_rejected": motion_b,
            }[key]

    with pytest.raises(ValueError, match="Non-numeric"):
        verify_dataset(Archive(), manifest)


def test_verify_rejects_non_finite_sequence():
    motion_a = make_motion(1)
    motion_a[0, 0, 0] = np.nan
    motion_b = make_motion(2)

    manifest = make_manifest(motion_a, motion_b)

    class Archive:
        files = ["pair_001_preferred", "pair_001_rejected"]

        def __getitem__(self, key):
            return {
                "pair_001_preferred": motion_a,
                "pair_001_rejected": motion_b,
            }[key]

    with pytest.raises(ValueError, match="Non-finite"):
        verify_dataset(Archive(), manifest)

def test_main_successful_pipeline(tmp_path, monkeypatch):
    import json

    pair_id = "pair_001"
    motion_a = make_motion(1)
    motion_b = make_motion(2)

    manifest = [{
        "training_pair_id": pair_id,
        "source_pair_index": 10,
        "component_id": "component_001",
        "preferred_sha256": hashlib.sha256(
            motion_a.tobytes()
        ).hexdigest(),
        "rejected_sha256": hashlib.sha256(
            motion_b.tobytes()
        ).hexdigest(),
    }]

    class FakeArchive:
        files = [
            pair_id + "_preferred",
            pair_id + "_rejected",
        ]

        def __getitem__(self, key):
            return {
                pair_id + "_preferred": motion_a,
                pair_id + "_rejected": motion_b,
            }[key]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class FakeModel:
        def __init__(self, feature_count):
            self.scale = np.ones(feature_count)
            self.coefficients = np.ones(feature_count)

        def predict_proba(self, a, b):
            return np.tile([[0.2, 0.8]], (len(a), 1))

        def predict(self, a, b):
            return np.ones(len(a), dtype=int)

    pilot_root = tmp_path / "pilot"
    pair_dir = pilot_root / pair_id
    pair_dir.mkdir(parents=True)

    (pair_dir / "preferred.mp4").touch()
    (pair_dir / "rejected.mp4").touch()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(batch_module, "PILOT_ROOT", pilot_root)
    monkeypatch.setattr(batch_module, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(batch_module, "OUTPUT_ROOT", tmp_path / "output")
    monkeypatch.setattr(
        batch_module.np,
        "load",
        lambda *args, **kwargs: FakeArchive(),
    )

    monkeypatch.setattr(
        batch_module,
        "extract_kinematic_features",
        lambda motion: {
            name: 1.0
            for name in batch_module.KINEMATIC_FEATURE_NAMES
        },
    )

    monkeypatch.setattr(
        batch_module,
        "extract_multimodal_features",
        lambda video, motion: {},
    )

    monkeypatch.setattr(
        batch_module,
        "build_multimodal_feature_vector",
        lambda features: np.ones(
            len(batch_module.MULTIMODAL_FEATURE_NAMES)
        ),
    )

    monkeypatch.setattr(
        batch_module,
        "KinematicPreferenceInference",
        lambda path: FakeModel(
            len(batch_module.KINEMATIC_FEATURE_NAMES)
        ),
    )

    monkeypatch.setattr(
        batch_module,
        "FusionPreferenceInference",
        lambda path: FakeModel(
            len(batch_module.MULTIMODAL_FEATURE_NAMES)
        ),
    )

    batch_module.main()

    output_root = tmp_path / "output"

    assert (output_root / "batch_predictions.csv").exists()
    assert (output_root / "feature_contributions.json").exists()
    assert (output_root / "failures.json").exists()
    assert (output_root / "summary.json").exists()

    summary = json.loads(
        (output_root / "summary.json").read_text(encoding="utf-8")
    )

    assert summary["manifest_pairs"] == 1
    assert summary["successful_pairs"] == 1
    assert summary["failed_pairs"] == 0
    assert summary["predictions_agree_count"] == 1

def test_main_records_missing_video_failure(tmp_path, monkeypatch):
    import json

    pair_id = "pair_missing_video"
    motion_a = make_motion(1)
    motion_b = make_motion(2)

    manifest = [{
        "training_pair_id": pair_id,
        "source_pair_index": 1,
        "component_id": "component_001",
        "preferred_sha256": hashlib.sha256(
            motion_a.tobytes()
        ).hexdigest(),
        "rejected_sha256": hashlib.sha256(
            motion_b.tobytes()
        ).hexdigest(),
    }]

    class FakeArchive:
        files = [
            pair_id + "_preferred",
            pair_id + "_rejected",
        ]

        def __getitem__(self, key):
            return {
                pair_id + "_preferred": motion_a,
                pair_id + "_rejected": motion_b,
            }[key]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    pilot_root = tmp_path / "pilot"
    (pilot_root / pair_id).mkdir(parents=True)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(batch_module, "PILOT_ROOT", pilot_root)
    monkeypatch.setattr(batch_module, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(batch_module, "OUTPUT_ROOT", tmp_path / "output")

    monkeypatch.setattr(
        batch_module.np,
        "load",
        lambda *args, **kwargs: FakeArchive(),
    )

    with pytest.raises(
        RuntimeError,
        match="No pilot pairs completed",
    ):
        batch_module.main()