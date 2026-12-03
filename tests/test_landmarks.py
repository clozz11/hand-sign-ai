"""Unit tests for landmark conversion and normalization."""

from __future__ import annotations

from dataclasses import dataclass
import unittest

import numpy as np

from hand_sign_ai.landmarks import FEATURE_COUNT, NUM_LANDMARKS, normalize_landmarks


@dataclass
class _DummyPoint:
    x: float
    y: float
    z: float


@dataclass
class _DummyHandLandmarks:
    landmark: list[_DummyPoint]


class TestNormalizeLandmarks(unittest.TestCase):
    def test_origin_and_scale_bounds(self) -> None:
        rng = np.random.default_rng(0)
        pts = rng.uniform(0.1, 0.9, size=(NUM_LANDMARKS, 3)).astype(np.float32)

        vec = normalize_landmarks(pts)

        self.assertEqual(vec.shape, (FEATURE_COUNT,))
        self.assertEqual(vec.dtype, np.float32)
        np.testing.assert_allclose(vec[:3], np.zeros(3, dtype=np.float32), atol=1e-7)
        self.assertAlmostEqual(float(np.max(np.abs(vec))), 1.0, places=5)

    def test_translation_and_scale_invariance(self) -> None:
        base = np.linspace(0.0, 1.0, NUM_LANDMARKS * 3, dtype=np.float32).reshape(NUM_LANDMARKS, 3)
        shifted_and_scaled = (base * 3.5) + np.array([10.0, -4.0, 2.5], dtype=np.float32)

        np.testing.assert_allclose(
            normalize_landmarks(base),
            normalize_landmarks(shifted_and_scaled),
            atol=1e-6,
        )

    def test_zero_variance_landmarks_return_zeros(self) -> None:
        pts = np.ones((NUM_LANDMARKS, 3), dtype=np.float32) * 0.5
        vec = normalize_landmarks(pts)
        np.testing.assert_array_equal(vec, np.zeros(FEATURE_COUNT, dtype=np.float32))

    def test_accepts_mediapipe_like_object(self) -> None:
        hand = _DummyHandLandmarks(
            landmark=[_DummyPoint(x=float(i) * 0.01, y=float(i) * 0.02, z=0.0) for i in range(NUM_LANDMARKS)]
        )
        vec = normalize_landmarks(hand)
        self.assertEqual(vec.shape, (FEATURE_COUNT,))
        self.assertAlmostEqual(float(np.max(np.abs(vec))), 1.0, places=5)

    def test_invalid_shape_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            normalize_landmarks(np.zeros((20, 3), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
