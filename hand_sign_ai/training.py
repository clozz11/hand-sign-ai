"""Model training, evaluation, and serialization utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from hand_sign_ai.config import TrainingConfig
from hand_sign_ai.dataset import HandSignDataset


@dataclass(frozen=True)
class TrainingResult:
    """Container for a trained model and its hold-out evaluation metrics."""

    model: RandomForestClassifier
    accuracy: float
    labels: list[str]
    report_text: str
    report_dict: dict[str, Any]
    confusion_matrix: list[list[int]]
    train_samples: int
    test_samples: int

    def to_metrics_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics (excluding the estimator binary) for JSON export."""
        payload = asdict(self)
        payload.pop("model", None)
        return payload


def train_and_evaluate(
    dataset: HandSignDataset,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    """Train a Random Forest classifier and evaluate it on a stratified test split."""
    cfg = config or TrainingConfig()
    class_counts = dataset.class_counts
    if len(class_counts) < 2:
        raise ValueError(
            f"Need at least 2 distinct gesture classes to train, found {len(class_counts)}."
        )

    underpopulated = {k: v for k, v in class_counts.items() if v < 2}
    if underpopulated:
        raise ValueError(
            "Each gesture class needs at least 2 samples for stratified splitting; "
            f"too few samples for: {underpopulated}."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        dataset.features,
        dataset.labels,
        test_size=cfg.test_size,
        stratify=dataset.labels,
        random_state=cfg.random_state,
    )

    model = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    labels = [str(label) for label in model.classes_]
    acc = float(accuracy_score(y_test, y_pred))
    report_text = str(classification_report(y_test, y_pred, zero_division=0))
    report_dict = dict(
        classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    )
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_).tolist()

    return TrainingResult(
        model=model,
        accuracy=acc,
        labels=labels,
        report_text=report_text,
        report_dict=report_dict,
        confusion_matrix=cm,
        train_samples=int(len(X_train)),
        test_samples=int(len(X_test)),
    )


def save_model(model: RandomForestClassifier, model_path: Path | str) -> Path:
    """Persist a trained classifier to disk using joblib."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def save_metrics(result: TrainingResult, metrics_path: Path | str) -> Path:
    """Write evaluation metrics to a formatted JSON file."""
    path = Path(metrics_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_metrics_dict(), indent=2), encoding="utf-8")
    return path


def load_model(model_path: Path | str) -> Any:
    """Load a persisted classifier from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Run training first."
        )
    return joblib.load(path)
