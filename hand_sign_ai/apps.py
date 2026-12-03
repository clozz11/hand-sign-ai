"""OpenCV webcam workflows and HUD rendering for data collection and live inference."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import time
from typing import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray

from hand_sign_ai.config import HandDetectorConfig, InferenceConfig, PathsConfig
from hand_sign_ai.dataset import DatasetWriter
from hand_sign_ai.landmarks import HandDetector, normalize_landmarks
from hand_sign_ai.predictor import Prediction, SignPredictor, predict_raw_label
from hand_sign_ai.training import load_model

KEY_ESCAPE = 27
KEY_SPACE = 32
KEY_BACKSPACE = 8


@contextmanager
def open_camera(camera_index: int = 0) -> Iterator[cv2.VideoCapture]:
    """Open an OpenCV video capture device and guarantee cleanup on exit."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Unable to open camera at index {camera_index}. "
            "Check webcam permissions or pass a different --camera index."
        )
    try:
        yield cap
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _draw_collection_hud(
    frame: NDArray[np.uint8],
    counts: dict[str, int],
    active_label: str | None,
) -> None:
    """Render recording instructions and per-label sample counts on the frame."""
    width = frame.shape[1]
    cv2.rectangle(frame, (0, 0), (width, 76), (18, 18, 18), -1)

    status = f"Recording: {active_label.upper()}" if active_label else "Hold [A-Z / 0-9] to record | ESC quit"
    color = (0, 220, 120) if active_label else (240, 240, 240)
    cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    summary = " ".join(f"{k.upper()}:{v}" for k, v in sorted(counts.items())) or "No samples recorded yet"
    cv2.putText(frame, summary, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 210, 80), 2)


def _draw_prediction_hud(
    frame: NDArray[np.uint8],
    prediction: Prediction,
    fps: float,
) -> None:
    """Render predicted sign, confidence, hold-to-confirm bar, FPS, and composed text."""
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (width, 96), (18, 18, 18), -1)

    pred_text = prediction.label.upper() if prediction.label else "-"
    header = f"Sign: {pred_text} ({prediction.confidence:.0%})"
    cv2.putText(frame, header, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 230, 118), 2)

    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(frame, fps_text, (width - 130, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2)

    cv2.putText(
        frame,
        f"Text: {prediction.text}",
        (12, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
    )

    # Stability progress bar along the bottom of the top HUD
    bar_width = int(width * prediction.stability_progress)
    cv2.rectangle(frame, (0, 90), (width, 96), (55, 55, 55), -1)
    if bar_width > 0:
        cv2.rectangle(frame, (0, 90), (bar_width, 96), (0, 230, 118), -1)

    cv2.putText(
        frame,
        "SPACE: space | BACKSPACE: delete | C: clear | ESC: quit",
        (12, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
    )


def run_collection(
    data_path: Path | str | None = None,
    camera_index: int = 0,
    detector_config: HandDetectorConfig | None = None,
) -> dict[str, int]:
    """Launch an interactive webcam session to record labeled hand-sign samples."""
    target_path = Path(data_path) if data_path else PathsConfig().data_path
    counts: dict[str, int] = {}

    with (
        DatasetWriter(target_path) as writer,
        HandDetector(detector_config) as detector,
        open_camera(camera_index) as cap,
    ):
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = detector.detect(rgb_frame)
            key = cv2.waitKey(1) & 0xFF

            if key == KEY_ESCAPE:
                break

            active_label: str | None = None
            if landmarks is not None:
                detector.draw_landmarks(frame, landmarks)
                if key != 255:
                    candidate = chr(key).lower()
                    if candidate.isalnum():
                        features = normalize_landmarks(landmarks)
                        writer.write_sample(candidate, features)
                        counts[candidate] = counts.get(candidate, 0) + 1
                        active_label = candidate

            _draw_collection_hud(frame, counts, active_label)
            cv2.imshow("Hand Sign AI - Collect Data", frame)

    return counts


def run_realtime(
    model_path: Path | str | None = None,
    inference_config: InferenceConfig | None = None,
    detector_config: HandDetectorConfig | None = None,
) -> str:
    """Run real-time hand-sign classification and word composition via webcam."""
    cfg = inference_config or InferenceConfig()
    target_model = Path(model_path) if model_path else PathsConfig().model_path
    model = load_model(target_model)
    predictor = SignPredictor(cfg)

    prev_time = time.perf_counter()

    with (
        HandDetector(detector_config) as detector,
        open_camera(cfg.camera_index) as cap,
    ):
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = detector.detect(rgb_frame)

            if landmarks is not None:
                detector.draw_landmarks(frame, landmarks)
                features = normalize_landmarks(landmarks)
                raw_label, confidence = predict_raw_label(model, features)
                prediction = predictor.update(raw_label, confidence)
            else:
                prediction = predictor.reset_hand()

            now = time.perf_counter()
            elapsed = max(now - prev_time, 1e-6)
            fps = 1.0 / elapsed
            prev_time = now

            _draw_prediction_hud(frame, prediction, fps)
            cv2.imshow("Hand Sign AI - Real-Time Inference", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == KEY_ESCAPE:
                break
            if key == KEY_SPACE:
                predictor.add_space()
            elif key == KEY_BACKSPACE:
                predictor.backspace()
            elif key in (ord("c"), ord("C")):
                predictor.clear_text()

    return predictor.text
