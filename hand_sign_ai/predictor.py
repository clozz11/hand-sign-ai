"""Temporal smoothing and text composition state machine for sign inference."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hand_sign_ai.config import InferenceConfig


@dataclass(frozen=True)
class Prediction:
    """Result of a single frame's smoothed prediction and text state."""

    label: str | None
    confidence: float
    stable_frames: int
    stability_progress: float
    committed_char: str | None
    text: str


def predict_raw_label(
    model: Any,
    features: NDArray[np.floating[Any]],
) -> tuple[str, float]:
    """Run classifier probability inference on a single 63D feature vector."""
    batch = np.asarray(features, dtype=np.float32).reshape(1, -1)
    probabilities = model.predict_proba(batch)[0]
    best_idx = int(np.argmax(probabilities))
    return str(model.classes_[best_idx]), float(probabilities[best_idx])


class SignPredictor:
    """Smooths frame-level predictions and commits stable signs into text."""

    def __init__(self, config: InferenceConfig | None = None) -> None:
        self.config = config or InferenceConfig()
        if self.config.smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1.")
        if self.config.confirm_frames < 1:
            raise ValueError("confirm_frames must be at least 1.")

        self._history: deque[str] = deque(maxlen=self.config.smoothing_window)
        self._last_label: str | None = None
        self._stable_frames: int = 0
        self._text: str = ""

    @property
    def text(self) -> str:
        """Return the current composed text buffer."""
        return self._text

    def reset_hand(self) -> Prediction:
        """Reset temporal smoothing state when no hand is visible in the frame."""
        self._history.clear()
        self._last_label = None
        self._stable_frames = 0
        return Prediction(
            label=None,
            confidence=0.0,
            stable_frames=0,
            stability_progress=0.0,
            committed_char=None,
            text=self._text,
        )

    def update(self, raw_label: str | None, confidence: float) -> Prediction:
        """Update smoothing window with a frame prediction and return current state."""
        smoothed_label: str | None = None
        effective_conf = 0.0

        if raw_label is not None and confidence >= self.config.min_confidence:
            self._history.append(raw_label)
            smoothed_label = Counter(self._history).most_common(1)[0][0]
            effective_conf = float(confidence)

        committed_char: str | None = None
        if smoothed_label is None:
            self._stable_frames = 0
        elif smoothed_label == self._last_label:
            self._stable_frames += 1
        else:
            self._stable_frames = 1

        if (
            smoothed_label is not None
            and self._stable_frames == self.config.confirm_frames
        ):
            committed_char = smoothed_label.upper()
            self._text += committed_char

        self._last_label = smoothed_label
        progress = min(1.0, self._stable_frames / self.config.confirm_frames)

        return Prediction(
            label=smoothed_label,
            confidence=effective_conf,
            stable_frames=self._stable_frames,
            stability_progress=progress,
            committed_char=committed_char,
            text=self._text,
        )

    def add_space(self) -> str:
        """Append a space character to the text buffer."""
        self._text += " "
        return self._text

    def backspace(self) -> str:
        """Remove the last character from the text buffer if non-empty."""
        self._text = self._text[:-1]
        return self._text

    def clear_text(self) -> str:
        """Clear the composed text buffer."""
        self._text = ""
        return self._text
