"""Visual-temporal feature extraction using dense optical flow."""

from pathlib import Path

import cv2
import numpy as np


VISUAL_FEATURE_NAMES = (
    "global_mean_flow",
    "mean_dynamic_flow",
    "median_dynamic_flow",
    "dynamic_flow_std",
    "dynamic_flow_p95",
    "dynamic_flow_max",
    "moving_pixel_ratio_1px",
    "dynamic_region_fraction",
    "temporal_flow_variation",
    "flow_field_change_mean",
    "background_flow_mean",
)


def _foreground_mask(
    frame: np.ndarray,
    background_bgr: tuple[int, int, int] = (244, 244, 244),
    threshold: float = 18.0,
) -> np.ndarray:
    """Estimate foreground pixels using colour distance from the background."""

    background = np.asarray(background_bgr, dtype=np.float32)
    frame_float = frame.astype(np.float32)

    distance = np.linalg.norm(
        frame_float - background,
        axis=2,
    )

    mask = (distance > threshold).astype(np.uint8)

    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    return mask.astype(bool)


def extract_visual_temporal_features(
    video_path: str | Path,
) -> dict[str, float]:
    """
    Extract 11 visual-temporal features from a rendered motion video.

    Frames are resized to 240x240 and processed using Farneback
    dense optical flow.

    This is the application implementation. Exact equivalence with
    the historical research extraction code has not been established.
    """

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError(
            "Unable to open the uploaded video. "
            "Please provide a valid, supported MP4 video."
        )

    frames = []

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            frame = cv2.resize(
                frame,
                (240, 240),
                interpolation=cv2.INTER_AREA,
            )

            frames.append(frame)

    finally:
        capture.release()

    if len(frames) != 60:
        raise ValueError(
            f"Expected 60 frames, received {len(frames)}."
        )

    flow_magnitudes = []
    foreground_magnitudes = []
    background_magnitudes = []
    moving_ratios = []
    dynamic_region_fractions = []
    flow_field_changes = []
    per_transition_foreground_means = []

    previous_gray = cv2.cvtColor(
        frames[0],
        cv2.COLOR_BGR2GRAY,
    )

    previous_flow = None

    for index in range(1, len(frames)):
        current_frame = frames[index]

        current_gray = cv2.cvtColor(
            current_frame,
            cv2.COLOR_BGR2GRAY,
        )

        flow = cv2.calcOpticalFlowFarneback(
            previous_gray,
            current_gray,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )

        magnitude, _ = cv2.cartToPolar(
            flow[..., 0],
            flow[..., 1],
        )

        mask = _foreground_mask(current_frame)

        foreground = magnitude[mask]
        background = magnitude[~mask]

        if foreground.size:
            foreground_magnitudes.append(foreground.copy())
            per_transition_foreground_means.append(float(np.mean(foreground)))

        if background.size:
            background_magnitudes.append(background.copy())

        flow_magnitudes.append(magnitude.ravel().copy())

        moving_ratios.append(
            float(np.mean(magnitude > 1.0))
        )

        dynamic_region_fractions.append(
            float(np.mean(mask))
        )

        if previous_flow is not None:
            flow_field_changes.append(
                float(np.mean(
                    np.linalg.norm(flow - previous_flow, axis=2)
                ))
            )

        previous_flow = flow
        previous_gray = current_gray

    all_flow = np.concatenate(flow_magnitudes).astype(np.float64)
    foreground_flow = (
        np.concatenate(foreground_magnitudes).astype(np.float64)
        if foreground_magnitudes
        else np.empty(0, dtype=np.float64)
    )
    background_flow = (
        np.concatenate(background_magnitudes).astype(np.float64)
        if background_magnitudes
        else np.empty(0, dtype=np.float64)
    )

    if all_flow.size == 0 or foreground_flow.size == 0:
        raise ValueError(
            "Unable to extract valid foreground optical flow."
        )

    features = {
        "global_mean_flow": np.mean(all_flow),
        "mean_dynamic_flow": np.mean(foreground_flow),
        "median_dynamic_flow": np.median(foreground_flow),
        "dynamic_flow_std": np.std(foreground_flow),
        "dynamic_flow_p95": np.percentile(foreground_flow, 95),
        "dynamic_flow_max": np.max(foreground_flow),
        "moving_pixel_ratio_1px": np.mean(moving_ratios),
        "dynamic_region_fraction": np.mean(
            dynamic_region_fractions
        ),
        "temporal_flow_variation": np.std(
            per_transition_foreground_means
        ),
        "flow_field_change_mean": np.mean(flow_field_changes),
        "background_flow_mean": (
            np.mean(background_flow)
            if background_flow.size
            else 0.0
        ),
    }

    result = {
        name: float(features[name])
        for name in VISUAL_FEATURE_NAMES
    }

    if not np.isfinite(list(result.values())).all():
        raise ValueError("Visual-temporal features contain non-finite values.")

    return result
