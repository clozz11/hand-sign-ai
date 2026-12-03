"""Unit tests for temporal smoothing and text composition."""

from __future__ import annotations

import unittest

from hand_sign_ai.config import InferenceConfig
from hand_sign_ai.predictor import SignPredictor


class TestSignPredictor(unittest.TestCase):
    def test_commits_character_only_after_confirm_frames(self) -> None:
        predictor = SignPredictor(
            InferenceConfig(smoothing_window=3, confirm_frames=3, min_confidence=0.6)
        )

        p1 = predictor.update("a", 0.9)
        p2 = predictor.update("a", 0.9)
        self.assertIsNone(p1.committed_char)
        self.assertIsNone(p2.committed_char)
        self.assertEqual(predictor.text, "")
        self.assertAlmostEqual(p2.stability_progress, 2 / 3, places=5)

        p3 = predictor.update("a", 0.9)
        self.assertEqual(p3.committed_char, "A")
        self.assertEqual(p3.text, "A")
        self.assertEqual(p3.stability_progress, 1.0)

        # Holding the same sign beyond confirm_frames does not spam duplicates
        p4 = predictor.update("a", 0.9)
        self.assertIsNone(p4.committed_char)
        self.assertEqual(p4.text, "A")

    def test_low_confidence_resets_stability(self) -> None:
        predictor = SignPredictor(
            InferenceConfig(smoothing_window=3, confirm_frames=2, min_confidence=0.7)
        )

        predictor.update("b", 0.85)
        low = predictor.update("b", 0.4)
        self.assertIsNone(low.label)
        self.assertEqual(low.stable_frames, 0)
        self.assertEqual(predictor.text, "")

    def test_reset_hand_clears_window_and_preserves_text(self) -> None:
        predictor = SignPredictor(
            InferenceConfig(smoothing_window=2, confirm_frames=2, min_confidence=0.6)
        )
        predictor.update("h", 0.95)
        predictor.update("h", 0.95)
        self.assertEqual(predictor.text, "H")

        reset = predictor.reset_hand()
        self.assertIsNone(reset.label)
        self.assertEqual(reset.text, "H")
        self.assertEqual(reset.stable_frames, 0)

    def test_text_editing_controls(self) -> None:
        predictor = SignPredictor(
            InferenceConfig(smoothing_window=1, confirm_frames=1, min_confidence=0.5)
        )
        predictor.update("h", 0.9)
        predictor.update("i", 0.9)
        predictor.add_space()
        predictor.update("a", 0.9)
        self.assertEqual(predictor.text, "HI A")

        predictor.backspace()
        self.assertEqual(predictor.text, "HI ")

        predictor.clear_text()
        self.assertEqual(predictor.text, "")


if __name__ == "__main__":
    unittest.main()
