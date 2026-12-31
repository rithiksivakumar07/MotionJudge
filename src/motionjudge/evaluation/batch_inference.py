"""Dataset-driven batch inference for the MotionJudge pilot dataset."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from motionjudge.features.kinematic import (
    KINEMATIC_FEATURE_NAMES,
    extract_kinematic_features,
)
from motionjudge.features.multimodal import (
    MULTIMODAL_FEATURE_NAMES,
    build_multimodal_feature_vector,
    extract_multimodal_features,
)
from motionjudge.models.inference import KinematicPreferenceInference
from motionjudge.models.fusion_inference import FusionPreferenceInference


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PILOT_ROOT = PROJECT_ROOT / "data" / "processed" / "pilot_250"
ARCHIVE_PATH = PILOT_ROOT / "motionjudge_pilot_250_motions_v1.npz"
MANIFEST_PATH = PILOT_ROOT / "training_render_manifest_PRIVATE_v1.json"

KINEMATIC_ARTIFACT = (
    PROJECT_ROOT / "artifacts" / "models" / "kinematic_baseline_v1"
    / "kinematic_baseline_v1.json"
)
FUSION_ARTIFACT = (
    PROJECT_ROOT / "artifacts" / "models" / "fusion_reconstruction_v1"
    / "fusion_reconstruction_v1.json"
)

OUTPUT_ROOT = PROJECT_ROOT / "reports" / "day23_batch_inference"


def verify_dataset(archive, manifest):
    """Verify pair IDs, sequence presence, shapes, and SHA-256 hashes."""

    pair_ids = [item["training_pair_id"] for item in manifest]

    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("Manifest contains duplicate pair IDs.")

    expected_keys = set()

    for item in manifest:
        pair_id = item["training_pair_id"]

        for side in ("preferred", "rejected"):
            key = pair_id + "_" + side
            expected_keys.add(key)

            if key not in archive.files:
                raise ValueError("Missing archive sequence: " + key)

            motion = archive[key]

            if motion.shape != (60, 25, 3):
                raise ValueError("Unexpected motion shape: " + key)

            if not np.issubdtype(motion.dtype, np.number):
                raise ValueError("Non-numeric motion sequence: " + key)

            if not np.isfinite(motion).all():
                raise ValueError("Non-finite motion sequence: " + key)

            actual_hash = hashlib.sha256(motion.tobytes()).hexdigest()
            expected_hash = item[side + "_sha256"]

            if actual_hash != expected_hash:
                raise ValueError("SHA-256 mismatch: " + key)

    if set(archive.files) != expected_keys:
        raise ValueError("Archive keys do not exactly match manifest pairs.")

    return len(pair_ids)


def contribution_values(features_a, features_b, scale, coefficients):
    """Calculate additive per-feature contributions to the A-preference logit."""

    difference = (features_a - features_b) / scale
    contributions = difference * coefficients

    return contributions


def build_model_results(
    model,
    features_a,
    features_b,
    feature_names,
):
    """Run vectorized inference and construct traceable pair-level results."""

    matrix_a = np.asarray(features_a, dtype=np.float64)
    matrix_b = np.asarray(features_b, dtype=np.float64)

    probabilities = model.predict_proba(matrix_a, matrix_b)
    predictions = model.predict(matrix_a, matrix_b)

    contributions = contribution_values(
        matrix_a,
        matrix_b,
        model.scale,
        model.coefficients,
    )

    results = []

    for index, prediction in enumerate(predictions):
        probability_b = float(probabilities[index, 0])
        probability_a = float(probabilities[index, 1])
        logit = float(np.sum(contributions[index]))

        results.append({
            "prediction": "A" if int(prediction) == 1 else "B",
            "probability_a": probability_a,
            "probability_b": probability_b,
            "logit_a": logit,
            "contributions": {
                name: float(contributions[index, column])
                for column, name in enumerate(feature_names)
            },
        })

    return results


def write_csv(path, rows):
    """Write flat pair-level inference results to CSV."""

    if not rows:
        return

    fields = list(rows[0].keys())

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("Loading pilot archive and manifest...")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    with np.load(ARCHIVE_PATH, allow_pickle=False) as archive:
        pair_count = verify_dataset(archive, manifest)
        print("Dataset integrity verified:", pair_count, "pairs")

        kinematic_a = []
        kinematic_b = []
        fusion_a = []
        fusion_b = []
        pair_records = []
        failures = []

        print("Extracting features...")

        for index, item in enumerate(manifest, start=1):
            pair_id = item["training_pair_id"]

            try:
                motion_a = archive[pair_id + "_preferred"]
                motion_b = archive[pair_id + "_rejected"]

                pair_dir = PILOT_ROOT / pair_id
                video_a = pair_dir / "preferred.mp4"
                video_b = pair_dir / "rejected.mp4"

                if not video_a.is_file() or not video_b.is_file():
                    raise FileNotFoundError(
                        "Missing preferred or rejected video for " + pair_id
                    )

                kin_a = extract_kinematic_features(motion_a)
                kin_b = extract_kinematic_features(motion_b)

                fusion_features_a = extract_multimodal_features(
                    video_a, motion_a
                )
                fusion_features_b = extract_multimodal_features(
                    video_b, motion_b
                )

                kin_vector_a = np.asarray(
                    [kin_a[name] for name in KINEMATIC_FEATURE_NAMES],
                    dtype=np.float64,
                )
                kin_vector_b = np.asarray(
                    [kin_b[name] for name in KINEMATIC_FEATURE_NAMES],
                    dtype=np.float64,
                )

                fusion_vector_a = build_multimodal_feature_vector(
                    fusion_features_a
                )
                fusion_vector_b = build_multimodal_feature_vector(
                    fusion_features_b
                )

                kinematic_a.append(kin_vector_a)
                kinematic_b.append(kin_vector_b)
                fusion_a.append(fusion_vector_a)
                fusion_b.append(fusion_vector_b)

                pair_records.append({
                    "training_pair_id": pair_id,
                    "source_pair_index": item["source_pair_index"],
                    "component_id": item["component_id"],
                })

            except Exception as error:
                failures.append({
                    "training_pair_id": pair_id,
                    "error_type": type(error).__name__,
                    "error": str(error),
                })

            if index % 10 == 0 or index == pair_count:
                print(
                    "Processed:",
                    index,
                    "/",
                    pair_count,
                    "| successful:",
                    len(pair_records),
                    "| failed:",
                    len(failures),
                )

        if not pair_records:
            raise RuntimeError("No pilot pairs completed feature extraction.")

        print("Loading inference models...")
        kinematic_model = KinematicPreferenceInference(KINEMATIC_ARTIFACT)
        fusion_model = FusionPreferenceInference(FUSION_ARTIFACT)

        print("Running vectorized Kinematic inference...")
        kinematic_results = build_model_results(
            kinematic_model,
            kinematic_a,
            kinematic_b,
            KINEMATIC_FEATURE_NAMES,
        )

        print("Running vectorized Fusion inference...")
        fusion_results = build_model_results(
            fusion_model,
            fusion_a,
            fusion_b,
            MULTIMODAL_FEATURE_NAMES,
        )

    output_rows = []

    for record, kin, fusion in zip(
        pair_records, kinematic_results, fusion_results
    ):
        output_rows.append({
            **record,
            "kinematic_prediction": kin["prediction"],
            "kinematic_probability_a": kin["probability_a"],
            "kinematic_probability_b": kin["probability_b"],
            "kinematic_logit_a": kin["logit_a"],
            "fusion_prediction": fusion["prediction"],
            "fusion_probability_a": fusion["probability_a"],
            "fusion_probability_b": fusion["probability_b"],
            "fusion_logit_a": fusion["logit_a"],
            "predictions_agree": (
                kin["prediction"] == fusion["prediction"]
            ),
        })

    write_csv(OUTPUT_ROOT / "batch_predictions.csv", output_rows)

    explanation_path = OUTPUT_ROOT / "feature_contributions.json"
    explanation_data = []

    for record, kin, fusion in zip(
        pair_records, kinematic_results, fusion_results
    ):
        explanation_data.append({
            "training_pair_id": record["training_pair_id"],
            "kinematic": kin["contributions"],
            "fusion": fusion["contributions"],
        })

    explanation_path.write_text(
        json.dumps(explanation_data, indent=2),
        encoding="utf-8",
    )

    failure_path = OUTPUT_ROOT / "failures.json"
    failure_path.write_text(
        json.dumps(failures, indent=2),
        encoding="utf-8",
    )

    summary = {
        "dataset": "MotionPercept MDM preference pilot",
        "dataset_role": "training-only pilot; not an independent test set",
        "manifest_pairs": pair_count,
        "successful_pairs": len(pair_records),
        "failed_pairs": len(failures),
        "kinematic_feature_count": len(KINEMATIC_FEATURE_NAMES),
        "fusion_feature_count": len(MULTIMODAL_FEATURE_NAMES),
        "predictions_agree_count": sum(
            row["predictions_agree"] for row in output_rows
        ),
        "predictions_disagree_count": sum(
            not row["predictions_agree"] for row in output_rows
        ),
        "kinematic_model_artifact": str(
            KINEMATIC_ARTIFACT.relative_to(PROJECT_ROOT)
        ),
        "fusion_model_artifact": str(
            FUSION_ARTIFACT.relative_to(PROJECT_ROOT)
        ),
        "outputs": [
            "batch_predictions.csv",
            "feature_contributions.json",
            "failures.json",
        ],
    }

    (OUTPUT_ROOT / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nBatch inference complete.")
    print(json.dumps(summary, indent=2))
    print("Output directory:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
