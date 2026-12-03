"""Unit tests for dataset I/O and classifier training pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from hand_sign_ai.config import TrainingConfig
from hand_sign_ai.dataset import DatasetWriter, load_dataset
from hand_sign_ai.landmarks import FEATURE_COUNT
from hand_sign_ai.training import load_model, save_metrics, save_model, train_and_evaluate


class TestDatasetAndTraining(unittest.TestCase):
    def test_writer_and_loader_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "landmarks.csv"
            with DatasetWriter(csv_path) as writer:
                for label, offset in (("A", 0.0), ("b", 5.0)):
                    for _ in range(10):
                        vec = rng.normal(loc=offset, scale=0.2, size=FEATURE_COUNT).astype(np.float32)
                        writer.write_sample(label, vec)

            dataset = load_dataset(csv_path)
            self.assertEqual(dataset.num_samples, 20)
            self.assertEqual(dataset.features.shape, (20, FEATURE_COUNT))
            self.assertEqual(dataset.class_counts, {"a": 10, "b": 10})

    def test_train_evaluate_save_and_load(self) -> None:
        rng = np.random.default_rng(42)
        features_a = rng.normal(loc=-2.0, scale=0.1, size=(20, FEATURE_COUNT)).astype(np.float32)
        features_b = rng.normal(loc=2.0, scale=0.1, size=(20, FEATURE_COUNT)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "landmarks.csv"
            model_path = Path(tmp) / "hand_sign.joblib"
            metrics_path = Path(tmp) / "metrics.json"

            with DatasetWriter(csv_path) as writer:
                for row in features_a:
                    writer.write_sample("a", row)
                for row in features_b:
                    writer.write_sample("b", row)

            dataset = load_dataset(csv_path)
            result = train_and_evaluate(
                dataset,
                config=TrainingConfig(n_estimators=20, test_size=0.25, random_state=42, n_jobs=1),
            )
            self.assertEqual(result.labels, ["a", "b"])
            self.assertEqual(result.accuracy, 1.0)
            self.assertEqual(result.train_samples, 30)
            self.assertEqual(result.test_samples, 10)

            save_model(result.model, model_path)
            save_metrics(result, metrics_path)

            loaded = load_model(model_path)
            pred = loaded.predict(features_b[:1])
            self.assertEqual(str(pred[0]), "b")
            self.assertTrue(metrics_path.exists())

    def test_rejects_invalid_label_and_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bad.csv"
            with DatasetWriter(csv_path) as writer:
                with self.assertRaises(ValueError):
                    writer.write_sample("!", np.zeros(FEATURE_COUNT, dtype=np.float32))
                with self.assertRaises(ValueError):
                    writer.write_sample("a", np.zeros(10, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
