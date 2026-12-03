"""Hand Sign AI: real-time hand gesture recognition using MediaPipe and scikit-learn."""

from hand_sign_ai.config import (
    HandDetectorConfig,
    InferenceConfig,
    PathsConfig,
    TrainingConfig,
)
from hand_sign_ai.landmarks import FEATURE_COUNT, NUM_LANDMARKS, normalize_landmarks
from hand_sign_ai.predictor import Prediction, SignPredictor

__all__ = [
    "FEATURE_COUNT",
    "HandDetectorConfig",
    "InferenceConfig",
    "NUM_LANDMARKS",
    "PathsConfig",
    "Prediction",
    "SignPredictor",
    "TrainingConfig",
    "normalize_landmarks",
]
