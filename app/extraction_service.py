from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from motionjudge.features.kinematic import (
    extract_kinematic_features,
    KINEMATIC_FEATURE_NAMES,
)
from motionjudge.features.multimodal import (
    extract_multimodal_features,
    build_multimodal_feature_vector,
    MULTIMODAL_FEATURE_NAMES,
)
from motionjudge.preprocessing.motion_validator import (
    validate_motion_sequence,
)


class MotionExtractionService:
    """Extract model-ready features from uploaded motion data."""

    @staticmethod
    def load_motion(motion_path: str | Path) -> np.ndarray:
        path = Path(motion_path)

        if path.suffix.lower() != ".npy":
            raise ValueError("Motion files must use the .npy format.")

        try:
            motion = np.load(path, allow_pickle=False)
        except (OSError, ValueError, EOFError) as error:
            raise ValueError("Unable to load the SMPL motion file.") from error

        return validate_motion_sequence(motion)

    def extract_kinematic(self, motion_path: str | Path) -> np.ndarray:
        motion = self.load_motion(motion_path)
        features = extract_kinematic_features(motion)

        if tuple(features.keys()) != KINEMATIC_FEATURE_NAMES:
            raise ValueError("Unexpected kinematic feature ordering.")

        vector = np.asarray(
            [features[name] for name in KINEMATIC_FEATURE_NAMES],
            dtype=np.float64,
        )

        if vector.shape != (9,) or not np.isfinite(vector).all():
            raise ValueError("Invalid kinematic feature vector.")

        return vector

    def extract_fusion(
        self,
        motion_path: str | Path,
        video_path: str | Path,
    ) -> np.ndarray:
        motion = self.load_motion(motion_path)
        video = Path(video_path)

        if video.suffix.lower() != ".mp4" or not video.is_file():
            raise ValueError("A valid MP4 video file is required.")

        features = extract_multimodal_features(video, motion)

        if tuple(features.keys()) != MULTIMODAL_FEATURE_NAMES:
            raise ValueError("Unexpected multimodal feature ordering.")

        vector = build_multimodal_feature_vector(features)

        if vector.shape != (18,) or not np.isfinite(vector).all():
            raise ValueError("Invalid multimodal feature vector.")

        return vector


extraction_service = MotionExtractionService()
