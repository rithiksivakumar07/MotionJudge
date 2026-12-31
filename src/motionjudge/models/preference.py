"""Kinematic pairwise preference model for MotionJudge."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from motionjudge.features.kinematic import KINEMATIC_FEATURE_NAMES


class KinematicPreferenceModel:
    """
    Bradley-Terry-style Logistic Regression model.

    Scaling is fitted on training motion-level features.
    Pairwise differences are constructed after scaling.

    Label convention:
        1 = motion A preferred
        0 = motion B preferred
    """

    def __init__(self, c: float = 1.0, random_state: int = 42):
        if c <= 0:
            raise ValueError("C must be positive.")

        self.c = c
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            C=c,
            fit_intercept=False,
            solver="lbfgs",
            max_iter=2000,
            random_state=random_state,
        )
        self.is_fitted = False

    def fit(
        self,
        features_a: np.ndarray,
        features_b: np.ndarray,
        labels: np.ndarray,
    ):
        """Fit using training pairs and reversal augmentation."""

        features_a = np.asarray(features_a, dtype=np.float64)
        features_b = np.asarray(features_b, dtype=np.float64)
        labels = np.asarray(labels)

        if features_a.ndim != 2 or features_b.ndim != 2:
            raise ValueError("Feature inputs must be two-dimensional.")

        if features_a.shape != features_b.shape:
            raise ValueError("Both feature arrays must have identical shapes.")

        if features_a.shape[1] != len(KINEMATIC_FEATURE_NAMES):
            raise ValueError("Unexpected kinematic feature count.")

        if len(labels) != len(features_a):
            raise ValueError("Number of labels must match number of pairs.")

        if len(labels) == 0:
            raise ValueError("At least one training pair is required.")

        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Labels must contain only 0 and 1.")

        if len(np.unique(labels)) != 2:
            raise ValueError("Training requires both preference classes.")

        if not np.isfinite(features_a).all() or not np.isfinite(features_b).all():
            raise ValueError("Feature arrays contain non-finite values.")

        # Fit scaler on training motion-level features only.
        training_motion_features = np.vstack((features_a, features_b))
        self.scaler.fit(training_motion_features)

        scaled_a = self.scaler.transform(features_a)
        scaled_b = self.scaler.transform(features_b)

        pair_differences = scaled_a - scaled_b

        # Pair reversal augmentation.
        augmented_x = np.vstack((pair_differences, -pair_differences))
        augmented_y = np.concatenate((labels, 1 - labels))

        self.model.fit(augmented_x, augmented_y)
        self.is_fitted = True

        return self

    def predict_proba(self, features_a: np.ndarray, features_b: np.ndarray):
        """Return probabilities for A being preferred and B being preferred."""

        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction.")

        features_a = np.asarray(features_a, dtype=np.float64)
        features_b = np.asarray(features_b, dtype=np.float64)

        if features_a.ndim != 2 or features_b.ndim != 2:
            raise ValueError("Feature inputs must be two-dimensional.")

        if features_a.shape != features_b.shape:
            raise ValueError("Both feature arrays must have identical shapes.")

        if features_a.shape[1] != len(KINEMATIC_FEATURE_NAMES):
            raise ValueError("Unexpected kinematic feature count.")

        if not np.isfinite(features_a).all() or not np.isfinite(features_b).all():
            raise ValueError("Feature arrays contain non-finite values.")

        scaled_a = self.scaler.transform(features_a)
        scaled_b = self.scaler.transform(features_b)

        differences = scaled_a - scaled_b
        return self.model.predict_proba(differences)

    def predict(self, features_a: np.ndarray, features_b: np.ndarray):
        """Predict the preferred motion for each pair."""
        probabilities = self.predict_proba(features_a, features_b)
        return self.model.classes_[np.argmax(probabilities, axis=1)]
