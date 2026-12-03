"""Centralized configuration dataclasses for Hand Sign AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem paths for datasets, trained models, and evaluation artifacts."""

    data_path: Path = Path("data") / "landmarks.csv"
    model_path: Path = Path("model") / "hand_sign.joblib"
    metrics_path: Path = Path("model") / "metrics.json"


@dataclass(frozen=True)
class HandDetectorConfig:
    """Configuration for MediaPipe Hands detection and tracking."""

    static_image_mode: bool = False
    max_num_hands: int = 1
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.6


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and split settings for classifier training."""

    test_size: float = 0.2
    random_state: int = 42
    n_estimators: int = 300
    n_jobs: int = -1


@dataclass(frozen=True)
class InferenceConfig:
    """Smoothing, confidence, and camera settings for real-time inference."""

    camera_index: int = 0
    smoothing_window: int = 12
    confirm_frames: int = 20
    min_confidence: float = 0.6
