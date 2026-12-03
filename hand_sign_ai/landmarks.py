"""MediaPipe hand detection wrapper and landmark feature normalization."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

import numpy as np
from numpy.typing import NDArray

from hand_sign_ai.config import HandDetectorConfig

NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
FEATURE_COUNT = NUM_LANDMARKS * COORDS_PER_LANDMARK


class LandmarkLike(Protocol):
    """Protocol matching a single 3D landmark point."""

    x: float
    y: float
    z: float


class HandLandmarksLike(Protocol):
    """Protocol matching MediaPipe's NormalizedLandmarkList."""

    landmark: Sequence[LandmarkLike]


def landmarks_to_array(hand_landmarks: HandLandmarksLike | NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    """Convert MediaPipe hand landmarks or an array-like object to a (21, 3) float32 array."""
    if isinstance(hand_landmarks, np.ndarray):
        points = np.asarray(hand_landmarks, dtype=np.float32)
    else:
        points = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32,
        )

    expected_shape = (NUM_LANDMARKS, COORDS_PER_LANDMARK)
    if points.shape != expected_shape:
        raise ValueError(
            f"Expected landmark shape {expected_shape}, got {points.shape}."
        )
    return points


def normalize_landmarks(
    hand_landmarks: HandLandmarksLike | NDArray[np.floating[Any]],
) -> NDArray[np.float32]:
    """Normalize 21 3D hand landmarks into a translation- and scale-invariant 63D vector.

    The wrist (landmark index 0) is shifted to the origin, and coordinates are divided
    by the maximum absolute coordinate value across all axes so values stay within [-1, 1].
    """
    points = landmarks_to_array(hand_landmarks).copy()
    points -= points[0]

    scale = float(np.max(np.abs(points)))
    if scale > 0.0:
        points /= scale

    return points.flatten()


class HandDetector:
    """Context-managed wrapper around MediaPipe Hands for single-hand landmark detection."""

    def __init__(self, config: HandDetectorConfig | None = None) -> None:
        import mediapipe as mp

        self.config = config or HandDetectorConfig()
        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._hands = self._mp_hands.Hands(
            static_image_mode=self.config.static_image_mode,
            max_num_hands=self.config.max_num_hands,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

    def __enter__(self) -> HandDetector:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def detect(self, rgb_frame: NDArray[np.uint8]) -> Any | None:
        """Return the first detected hand's landmarks from an RGB image, or None."""
        result = self._hands.process(rgb_frame)
        if not result.multi_hand_landmarks:
            return None
        return result.multi_hand_landmarks[0]

    def draw_landmarks(self, bgr_frame: NDArray[np.uint8], hand_landmarks: Any) -> None:
        """Render the 21-point hand skeleton onto a BGR OpenCV frame in place."""
        self._mp_draw.draw_landmarks(
            bgr_frame,
            hand_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
        )

    def close(self) -> None:
        """Release underlying MediaPipe graph resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None
